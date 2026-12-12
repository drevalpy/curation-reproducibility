"""Tests for renaming a preparer's wells into the columns ``drevalpy.curation.curate()`` reads."""

import numpy as np
import pandas as pd

from data_curation.response.prepare.wells import SeriesSpec, Wells, metadata_columns, to_wells

#: The columns of a spec that defines culture, key and position but none of the other fields.
FULL_COLUMNS = ("sample", "drug", "concentration", "intensity", "culture", "replicate", "position")

SPEC = SeriesSpec(
    sample="cell",
    drug="compound",
    key=("barcode", "slot"),
    culture=("stock",),
    metadata=("barcode", "DATE"),
    position="pos",
)


def _frame(**overrides) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "cell": ["c1", "c1"],
            "compound": [1001.0, 1001.0],
            "concentration": [0.1, 1.0],
            "intensity": [0.9, 0.4],
            "barcode": ["P1", "P1"],
            "slot": [4.0, np.nan],
            "stock": ["s", "s"],
            "pos": [3, 7],
            "DATE": ["2020-01-01", "2020-01-01"],
        }
    )
    return frame.assign(**overrides)


class TestToWells:
    def test_columns_are_curates_then_the_raw_metadata(self) -> None:
        wells = to_wells(Wells(_frame(), SPEC))
        assert list(wells.columns) == [*FULL_COLUMNS, "barcode", "DATE"]
        assert metadata_columns(wells) == ["barcode", "DATE"]

    def test_key_columns_are_joined_into_the_replicate_label(self) -> None:
        wells = to_wells(Wells(_frame(), SPEC))
        assert wells["replicate"].astype(str).tolist() == ["P1:4", "P1:"]
        assert wells["culture"].astype(str).tolist() == ["s", "s"]

    def test_identifiers_and_positions_pass_through_unchanged(self) -> None:
        wells = to_wells(Wells(_frame(), SPEC))
        assert wells["sample"].tolist() == ["c1", "c1"]
        assert wells["drug"].tolist() == [1001.0, 1001.0]
        assert wells["position"].tolist() == [3, 7]

    def test_columns_mixing_types_are_written_as_strings(self, tmp_path) -> None:
        frame = _frame(cell=[906, "ACH-1"])
        wells = to_wells(Wells(frame, SPEC))
        assert wells["sample"].tolist() == ["906", "ACH-1"]
        assert wells["DATE"].tolist() == ["2020-01-01", "2020-01-01"]

        wells = to_wells(Wells(_frame(DATE=[102720, "102721"], barcode=[None, "P1"]), SPEC))
        assert wells["DATE"].tolist() == ["102720", "102721"]
        assert wells["barcode"].tolist() == [None, "P1"]
        wells.to_parquet(tmp_path / "wells.parquet", index=False)

    def test_a_spec_without_key_culture_or_position_leaves_those_columns_out(self) -> None:
        wells = to_wells(Wells(_frame(), SeriesSpec(sample="cell", drug="compound")))
        assert list(wells.columns) == ["sample", "drug", "concentration", "intensity"]

    def test_the_hierarchy_columns_are_joined_like_the_replicate_label(self) -> None:
        spec = SeriesSpec(
            sample="cell", drug="compound", screen=("stock",), culture=("stock", "slot"), plate=("barcode",)
        )
        wells = to_wells(Wells(_frame(), spec))
        assert list(wells.columns) == ["sample", "drug", "concentration", "intensity", "screen", "culture", "plate"]
        assert wells["screen"].astype(str).tolist() == ["s", "s"]
        assert wells["culture"].astype(str).tolist() == ["s:4", "s:"]
        assert wells["plate"].astype(str).tolist() == ["P1", "P1"]

    def test_dates_are_iso_strings_whatever_their_input_form(self) -> None:
        spec = SeriesSpec(sample="cell", drug="compound", date="DATE")
        for raw in (
            ["2020-01-31", None],
            [20200131, np.nan],
            ["20200131", None],
            [20200131.0, None],
            pd.to_datetime(["2020-01-31", None]),
            ["2020-01-31T23:00:00", "garbage"],
        ):
            wells = to_wells(Wells(_frame(DATE=raw), spec))
            assert wells["date"].tolist() == ["2020-01-31", None]

    def test_assay_is_kept_and_the_numeric_conditions_are_floats(self) -> None:
        spec = SeriesSpec(sample="cell", drug="compound", assay="a", duration_h="h", seeding_density="d")
        wells = to_wells(Wells(_frame(a=["Glo", None], h=[72, None], d=["1000", None]), spec))
        assert list(wells.columns)[4:] == ["assay", "duration_h", "seeding_density"]
        assert wells["assay"].tolist() == ["Glo", None]
        assert wells["duration_h"].dtype == float
        assert wells["duration_h"].tolist()[0] == 72.0
        assert np.isnan(wells["duration_h"].tolist()[1])
        assert wells["seeding_density"].tolist()[0] == 1000.0

    def test_every_raw_column_the_spec_reads_is_listed(self) -> None:
        spec = SeriesSpec(
            sample="cell",
            drug="compound",
            key=("k",),
            culture=("c",),
            screen=("s",),
            plate=("p",),
            date="dt",
            assay="a",
            duration_h="h",
            seeding_density="d",
            metadata=("m",),
            position="pos",
        )
        assert spec.columns == [
            "cell", "compound", "concentration", "intensity", "k", "c", "s", "p", "dt", "a", "h", "d", "pos", "m",
        ]  # fmt: skip

    def test_curate_accepts_the_result(self) -> None:
        from drevalpy.curation import curate

        frame = pd.DataFrame(
            {
                "cell": ["c1"] * 5,
                "compound": ["d"] * 5,
                "concentration": [0.001, 0.01, 0.1, 1.0, 10.0],
                "intensity": [1.0, 0.95, 0.7, 0.3, 0.1],
                "barcode": ["P1"] * 5,
                "slot": [1] * 5,
                "stock": ["s"] * 5,
                "pos": range(5),
                "DATE": ["x"] * 5,
            }
        )
        wells = to_wells(Wells(frame, SPEC))
        # Shim until drevalpy is pinned to the v2 contract (package P8).
        metadata = metadata_columns(wells)
        wells = wells.rename(columns={"culture": "experiment"})

        adata = curate(wells, metadata=metadata, max_workers=1, fit_speed="fast")

        assert adata.obs_names.tolist() == ["c1"]
