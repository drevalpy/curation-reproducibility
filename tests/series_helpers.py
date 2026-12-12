"""Number a preparer's wells into series the way ``fit_curves`` does, for the preparer tests."""

import pandas as pd
from drevalpy.curation._series import number_series

from data_curation.response.prepare.wells import Wells, metadata_columns, to_wells


def number(wells: Wells, *, min_concentrations: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a preparer's output through ``to_wells`` and curate's series numbering.

    Returns:
        The viability table and the series table.
    """
    frame = to_wells(wells)
    return number_series(frame, metadata=metadata_columns(frame), min_concentrations=min_concentrations)
