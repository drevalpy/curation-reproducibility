"""Tests for re-keying and restricting the replicate-fits table."""

import numpy as np
import pandas as pd
import pytest

from data_curation.response.replicate_fits import DRUG_COLUMN, canonicalize, restrict


def _native_table() -> pd.DataFrame:
    """A table as ``curate()`` writes it: keyed by native labels, text as categoricals."""
    samples = ["c1", "c2", "c1", "c3"]
    drugs = ["d1", "d2", "d2", "d1"]
    table = pd.DataFrame(
        {
            "sample_id": samples,
            "pubchem_id": drugs,
            "native_sample": samples,
            "native_drug": drugs,
            "replicate": np.zeros(4, dtype=np.int32),
            "series_key": ["0", "0", "0", "0"],
            "culture": ["a", "b", "c", "d"],
            "biological_replicate": np.zeros(4, dtype=np.int32),
            "technical_replicate": np.zeros(4, dtype=np.int32),
            "in_pooled_fit": [True, True, False, True],
            "ic50_range": pd.Categorical(
                ["within", "below", None, "within"], categories=["below", "within", "above"], ordered=True
            ),
            "status": ["fitted", "fitted", "too_few_doses", "fitted"],
            "pEC50": np.array([1.0, 2.0, np.nan, 3.0], dtype=np.float32),
        }
    )
    for column in ("sample_id", "pubchem_id", "native_sample", "native_drug", "status", "culture", "series_key"):
        table[column] = table[column].astype("category")
    return table


_SAMPLES = pd.Series({"c1": "C1", "c2": "C2"})
_DRUGS = pd.Series({"d1": "1", "d2": "2"})


class TestCanonicalize:
    def test_keys_are_renamed_and_natives_kept(self) -> None:
        table = canonicalize(_native_table(), _SAMPLES, _DRUGS)
        assert table[["sample_id", DRUG_COLUMN, "native_sample"]].astype(str).values.tolist() == [
            ["C1", "1", "c1"],
            ["C2", "2", "c2"],
            ["C1", "2", "c1"],
        ]

    def test_unresolved_rows_are_dropped_and_their_categories_with_them(self) -> None:
        table = canonicalize(_native_table(), _SAMPLES, _DRUGS)
        assert "c3" not in table["native_sample"].cat.categories
        assert list(table["status"].cat.categories) == ["fitted", "too_few_doses"]

    def test_the_ic50_range_keeps_its_three_ordered_categories(self) -> None:
        table = canonicalize(_native_table(), pd.Series({"c2": "C2"}), _DRUGS)
        assert list(table["ic50_range"].cat.categories) == ["below", "within", "above"]
        assert table["ic50_range"].cat.ordered

    def test_the_column_order_is_kept(self) -> None:
        assert list(canonicalize(_native_table(), _SAMPLES, _DRUGS).columns) == list(_native_table().columns)

    def test_two_natives_onto_one_canonical_keep_their_own_rows(self) -> None:
        table = canonicalize(_native_table(), pd.Series({"c1": "C", "c2": "C", "c3": "C"}), _DRUGS)
        assert table["sample_id"].astype(str).tolist() == ["C"] * 4
        assert table["native_sample"].astype(str).tolist() == ["c1", "c2", "c1", "c3"]


_HIERARCHY = ["replicate", "biological_replicate", "technical_replicate"]


def _merged_drugs(cultures: list[str | None], drugs: list[str], keys: list[str]) -> pd.DataFrame:
    """Series of one cell line and two native drugs of one compound, as ``curate()`` numbers them: per native pair."""
    table = pd.DataFrame(
        {
            "sample_id": "c1",
            "pubchem_id": drugs,
            "native_sample": "c1",
            "native_drug": drugs,
            "replicate": 0,
            "series_key": keys,
            "culture": cultures,
            "biological_replicate": 0,
            "technical_replicate": 0,
            "in_pooled_fit": True,
            "status": "fitted",
        }
    )
    for column in _HIERARCHY:
        table[column] = table[column].astype(np.int32)
    for column in ("sample_id", "pubchem_id", "native_sample", "native_drug", "status", "culture", "series_key"):
        table[column] = table[column].astype("category")
    return table


class TestRenumbering:
    """Two native IDs of one canonical pair: the hierarchy is numbered per canonical pair."""

    def test_cultures_of_two_native_drugs_are_different_biological_replicates(self) -> None:
        native = _merged_drugs(["day1", "day2"], ["1001", "1002"], ["0", "0"])
        table = canonicalize(native, pd.Series({"c1": "C1"}), pd.Series({"1001": "5", "1002": "5"}))
        assert table["biological_replicate"].tolist() == [0, 1]
        assert table["technical_replicate"].tolist() == [0, 0]
        assert table["replicate"].tolist() == [0, 1]

    def test_one_culture_seen_by_two_native_drugs_holds_technical_replicates(self) -> None:
        native = _merged_drugs(["day1", "day1", "day2"], ["1001", "1002", "1002"], ["0", "0", "1"])
        table = canonicalize(native, pd.Series({"c1": "C1"}), pd.Series({"1001": "5", "1002": "5"}))
        assert table[_HIERARCHY].values.tolist() == [[0, 0, 0], [1, 0, 1], [2, 1, 0]]

    def test_unlabelled_series_of_two_native_drugs_are_two_cultures(self) -> None:
        native = _merged_drugs([None, None], ["1001", "1002"], ["0", "0"])
        table = canonicalize(native, pd.Series({"c1": "C1"}), pd.Series({"1001": "5", "1002": "5"}))
        assert table["biological_replicate"].tolist() == [0, 1]

    def test_series_outside_the_pooled_fit_come_last_in_the_flat_numbering(self) -> None:
        native = _merged_drugs(["day1", "day2"], ["1001", "1002"], ["0", "0"])
        native["in_pooled_fit"] = [False, True]
        table = canonicalize(native, pd.Series({"c1": "C1"}), pd.Series({"1001": "5", "1002": "5"}))
        assert table["replicate"].tolist() == [1, 0]
        assert table["biological_replicate"].tolist() == [0, 1]

    def test_a_pair_of_one_native_drug_keeps_its_numbers_and_dtypes(self) -> None:
        native = _merged_drugs(["day1", "day1", "day2"], ["1001"] * 3, ["0", "1", "0"])
        native[_HIERARCHY] = np.array([[0, 0, 0], [1, 0, 1], [2, 1, 0]], dtype=np.int32)
        table = canonicalize(native, pd.Series({"c1": "C1"}), pd.Series({"1001": "5"}))
        assert table[_HIERARCHY].values.tolist() == native[_HIERARCHY].values.tolist()
        assert (table[_HIERARCHY].dtypes == np.int32).all()


def _canonical_table() -> pd.DataFrame:
    return canonicalize(_native_table(), pd.Series({"c1": "C1", "c2": "C2", "c3": "C3"}), _DRUGS)


class TestRestrict:
    def test_only_listed_samples_and_drugs_are_kept(self) -> None:
        table = restrict(_canonical_table(), pd.Index(["C2"]), pd.Index(["1", "2"]))
        assert table[["sample_id", DRUG_COLUMN]].astype(str).values.tolist() == [["C2", "2"]]

    def test_unused_categories_are_dropped(self) -> None:
        table = restrict(_canonical_table(), pd.Index(["C2"]), pd.Index(["2"]))
        assert list(table["sample_id"].cat.categories) == ["C2"]

    @pytest.mark.parametrize("samples", [pd.Index([]), pd.Index(["nope"])])
    def test_nothing_matching_gives_an_empty_table(self, samples: pd.Index) -> None:
        assert restrict(_canonical_table(), samples, pd.Index(["1"])).empty
