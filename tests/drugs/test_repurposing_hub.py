"""Drug Repurposing Hub lookup."""

from upath import UPath

from data_curation.drugs.ontology.repurposing_hub import RepurposingHub

KEY = "AAAAAAAAAAAAAA-UHFFFAOYSA-N"
OTHER_STEREO = "AAAAAAAAAAAAAA-STEREOSTER-N"


def _hub(tmp_dir: UPath) -> RepurposingHub:
    drugs = tmp_dir / "drugs.txt"
    drugs.write_text(
        "!Source\tThe Hub\n"
        "pert_iname\tclinical_phase\tmoa\ttarget\n"
        "druga\tLaunched\tEGFR inhibitor\tEGFR|ERBB2\n"
        "drugb\tPreclinical\tPLK inhibitor\tPLK1\n"
        "unannotated\tPreclinical\t\t\n"
    )
    samples = tmp_dir / "samples.txt"
    samples.write_text(
        "!Restrictions\tnon-commercial\n"
        "broad_id\tpert_iname\tInChIKey\tpubchem_cid\n"
        f"BRD-K00000001-001-01-1\tdruga\t{KEY}\t100\n"
        f"BRD-K00000002-001-01-1\tdrugb\t{OTHER_STEREO}\t200\n"
        "BRD-K00000003-001-01-1\tunannotated\tZZZZZZZZZZZZZZ-UHFFFAOYSA-N\t300\n"
    )
    return RepurposingHub(drugs, samples)


def test_match_by_full_key_cid_and_broad_id(tmp_dir: UPath) -> None:
    hub = _hub(tmp_dir)
    entry = hub.match([KEY])
    assert entry is not None
    assert (entry.name, entry.moa_classes, entry.genes) == ("druga", ("EGFR inhibitor",), ("EGFR", "ERBB2"))
    by_cid = hub.match([], cid="200")
    by_broad_id = hub.match([], broad_ids=["BRD-K00000002"])
    assert by_cid is not None
    assert by_broad_id is not None
    assert by_cid.name == by_broad_id.name == "drugb"


def test_an_ambiguous_connectivity_block_matches_nothing(tmp_dir: UPath) -> None:
    hub = _hub(tmp_dir)
    assert hub.match(["AAAAAAAAAAAAAA-THIRDFORM-N"]) is None
    assert hub.match(["ZZZZZZZZZZZZZZ-UHFFFAOYSA-N"]) is None
