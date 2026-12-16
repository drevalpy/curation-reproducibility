"""Cached PubChem synonyms."""

import json

import pytest
from upath import UPath

from data_curation.drugs.ontology import synonyms


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synonyms.time, "sleep", lambda _s: None)


def test_only_uncached_cids_are_fetched_and_missing_records_are_cached(
    tmp_dir: UPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_dir / "cache.json"
    cache.write_text(json.dumps({"1": ["aspirin"]}))
    requested: list[str] = []

    def request(_url: str, data: dict[str, str]) -> dict:
        requested.append(data["cid"])
        return {"InformationList": {"Information": [{"CID": 2, "Synonym": ["caffeine", "CHEBI:27732"]}]}}

    monkeypatch.setattr(synonyms, "_request", request)
    failures: list[tuple[str, str]] = []
    found = synonyms.fetch_synonyms(["1", "2", "3"], failures, cache)
    assert requested == ["2,3"]
    assert found == {"1": ["aspirin"], "2": ["caffeine", "CHEBI:27732"], "3": []}
    assert json.loads(cache.read_text())["3"] == []
    assert synonyms.chebi_id(found["2"]) == "CHEBI:27732"


def test_failed_batches_are_recorded_per_cid_and_not_cached(tmp_dir: UPath, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_args: object, **_kwargs: object) -> dict:
        raise synonyms.PubChemUnavailable("down")

    monkeypatch.setattr(synonyms, "_request", failing)
    failures: list[tuple[str, str]] = []
    assert synonyms.fetch_synonyms(["1", "2"], failures, tmp_dir / "cache.json") == {}
    assert [query for query, _ in failures] == ["synonyms:1", "synonyms:2"]
    assert not (tmp_dir / "cache.json").exists()
