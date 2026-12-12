"""Number a preparer's wells into series the way ``fit_curves`` does, for the preparer tests."""

from drevalpy.curation._series import Series, number_series

from data_curation.response.prepare.wells import Wells, metadata_columns, to_wells

_NEW_COLUMNS = ["screen", "plate", "date", "assay", "duration_h", "seeding_density"]


def number(wells: Wells, *, min_doses: int = 1) -> Series:
    """Run a preparer's output through ``to_wells`` and curate's series numbering."""
    frame = to_wells(wells)
    metadata = metadata_columns(frame)
    # Shim until drevalpy is pinned to the v2 contract (package P8).
    frame = frame.rename(columns={"culture": "experiment"}).drop(columns=_NEW_COLUMNS, errors="ignore")
    return number_series(frame, metadata=metadata, min_doses=min_doses)
