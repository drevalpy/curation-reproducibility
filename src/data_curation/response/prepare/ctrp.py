"""Prepare CTRPv1 and CTRPv2 drug response data for curve fitting.

Both are Broad CTD^2 screens of named cell lines, but they publish different
viability representations: CTRPv1 ships an already DMSO-normalized percent
viability, while CTRPv2 ships a log2 fold change against DMSO that has to be
linearized.

A CTRPv2 series is one compound's dose series on one assay plate of one
experiment (``experiment_id``, ``assay_plate_barcode``). Plates of the same
experiment are technical replicates, other experiments biological ones. The culture is the
``experiment_id``, the plate its ``assay_plate_barcode``, the screen the ``run_id`` and the date
the experiment's earliest ``experiment_date``; an experiment listed under several runs or dates
keeps the first run and date, and all of them in the ``run_ids`` and ``transfer_dates`` metadata.
CTRPv2 is read out with CellTiter-Glo after 72 h (Seashore-Ludlow et al. 2015, Cancer Discovery). The well
table has no well column, so its row order is the position that splits a series
duplicated on one plate.

CTRPv1 has no experiment-level metadata and its published data is already
aggregated, so every (cell line, compound) is a single series. Its assay is CellTiter-Glo
for 72 h (Basu et al. 2013, Cell).

Identifiers stay native - ``ccl_name`` for the sample, ``cpd_name`` (v1) or
``master_cpd_id`` (v2) for the drug - and are resolved in
``harmonize_response`` after the fit. Keeping the name unresolved here is what
lets the Cellosaurus rescue of the 52 cell lines Cell Model Passports does not
carry cost no re-fit: their curves are fitted regardless.
"""

import logging

import numpy as np
import pandas as pd
from upath import UPath

from data_curation.core.paths import find_file
from data_curation.response.prepare.wells import SeriesSpec, Wells

logger = logging.getLogger(__name__)

#: Native identifier columns, per format.
SAMPLE_COLUMN = "ccl_name"
CTRPV1_DRUG_COLUMN = "cpd_name"
CTRPV2_DRUG_COLUMN = "master_cpd_id"

#: Row number of a well in the raw table, the only within-plate order CTRPv2 publishes.
ROW_COLUMN = "row_number"

#: ``meta.per_experiment`` columns carried into the series table.
EXPERIMENT_METADATA = (
    "run_id",
    "experiment_date",
    "culture_media",
    "cells_per_well",
    "growth_mode",
    "baseline_signal",
)

#: Derived columns of the spec: the first run and date of an experiment, and the assay conditions.
SCREEN_COLUMN = "screen_run_id"
DATE_COLUMN = "first_experiment_date"
ASSAY_COLUMN = "assay_name"
DURATION_COLUMN = "duration_hours"
_ASSAY = "CellTiter-Glo"  # Basu et al. 2013, Cell (v1); Seashore-Ludlow et al. 2015, Cancer Discovery (v2)
_DURATION_H = 72.0  # same two sources

CTRPV1_SPEC = SeriesSpec(sample=SAMPLE_COLUMN, drug=CTRPV1_DRUG_COLUMN, assay=ASSAY_COLUMN, duration_h=DURATION_COLUMN)

CTRPV2_SPEC = SeriesSpec(
    sample=SAMPLE_COLUMN,
    drug=CTRPV2_DRUG_COLUMN,
    key=("experiment_id", "assay_plate_barcode"),
    screen=(SCREEN_COLUMN,),
    culture=("experiment_id",),
    plate=("assay_plate_barcode",),
    date=DATE_COLUMN,
    assay=ASSAY_COLUMN,
    duration_h=DURATION_COLUMN,
    seeding_density="cells_per_well",
    metadata=("run_ids", "transfer_dates", "culture_media", "growth_mode", "baseline_signal"),
    position=ROW_COLUMN,
)

#: Columns read from the ~800 MB well table.
_CTRPV2_WELL_COLUMNS = frozenset(
    ["experiment_id", "assay_plate_barcode", "bsub_value_log2", "cpd_conc_umol", CTRPV2_DRUG_COLUMN]
)

_VALUE_SEPARATOR = ";"


def prepare_ctrpv1(raw_dir: UPath) -> Wells:
    """Read CTRPv1 viability, which ``cpd_avg_pv`` already reports fractionally.

    Args:
        raw_dir: Raw response directory for the dataset.

    Returns:
        Long-form viability keyed by ``ccl_name`` and ``cpd_name``, one series per pair.
    """
    raw_file = find_file(raw_dir, "*avg_pct_viability_data*")
    logger.info("Reading CTRPv1 viability data from %s", raw_file)
    df = pd.read_csv(str(raw_file), sep="\t", low_memory=False)

    df["intensity"] = df["cpd_avg_pv"].clip(0, None)
    df["concentration"] = df["cpd_conc_umol"]
    df[ASSAY_COLUMN] = _ASSAY
    df[DURATION_COLUMN] = _DURATION_H
    return Wells(df[CTRPV1_SPEC.columns], CTRPV1_SPEC)


def prepare_ctrpv2(raw_dir: UPath) -> Wells:
    """Linearize CTRPv2's log2 background-subtracted values and join metadata.

    Args:
        raw_dir: Raw response directory for the dataset.

    Returns:
        Wells keyed by ``ccl_name`` and ``master_cpd_id``, grouped into series per experiment and plate.
    """
    raw_file = find_file(raw_dir, "*data.per_cpd_well*")
    logger.info("Reading CTRPv2 viability data from %s", raw_file)
    df = pd.read_csv(
        str(raw_file),
        sep="\t",
        usecols=lambda column: column in _CTRPV2_WELL_COLUMNS,
        dtype={"assay_plate_barcode": "category"},
    )
    df[ROW_COLUMN] = np.arange(len(df))

    experiments = _per_experiment(pd.read_csv(str(find_file(raw_dir, "*meta.per_experiment*")), sep="\t"))
    cell_lines = pd.read_csv(str(find_file(raw_dir, "*meta.per_cell_line*")), sep="\t")

    # experiment_id -> master_ccl_id -> ccl_name
    df = df.merge(experiments, on="experiment_id", how="left")
    df = df.merge(cell_lines[["master_ccl_id", SAMPLE_COLUMN]], on="master_ccl_id", how="left")

    # bsub_value_log2 is log2 fold-change vs DMSO; convert to linear viability.
    df["intensity"] = np.power(2.0, df["bsub_value_log2"]).clip(0, None)
    df["concentration"] = df["cpd_conc_umol"]
    df[ASSAY_COLUMN] = _ASSAY
    df[DURATION_COLUMN] = _DURATION_H
    return Wells(df[CTRPV2_SPEC.columns], CTRPV2_SPEC)


def _per_experiment(experiments: pd.DataFrame) -> pd.DataFrame:
    """One row per ``experiment_id``: its cell line and its metadata.

    Some experiments are listed once per plating date; joining those rows as they
    are would duplicate every well, so their differing values are ``;``-joined. The
    screen is the first (sorted) ``run_id`` and the date the earliest ``experiment_date``
    (``YYYYMMDD``, so the sorted first); every run and date stays in ``run_ids`` and
    ``transfer_dates``.
    """
    present = [column for column in EXPERIMENT_METADATA if column in experiments.columns]
    aggregated = experiments.groupby("experiment_id", sort=False).agg(
        master_ccl_id=("master_ccl_id", "first"),
        **{column: (column, _join_distinct) for column in present},
    )
    out = aggregated.reset_index().reindex(columns=["experiment_id", "master_ccl_id", *EXPERIMENT_METADATA])
    out[SCREEN_COLUMN] = out["run_id"].map(_first_value)
    out[DATE_COLUMN] = out["experiment_date"].map(_first_value)
    return out.rename(columns={"run_id": "run_ids", "experiment_date": "transfer_dates"})


def _first_value(joined: str | None) -> str | None:
    """The first of a ``;``-joined value, or missing."""
    return joined.split(_VALUE_SEPARATOR)[0] if isinstance(joined, str) else None


def _join_distinct(values: pd.Series) -> str | None:
    """The distinct non-missing values of *values*, sorted and ``;``-joined."""
    distinct = sorted({str(value) for value in values.dropna()})
    return _VALUE_SEPARATOR.join(distinct) if distinct else None
