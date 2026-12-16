"""Hand-made identity decisions that the rules in ``drugs/identity.py`` cannot take.

``resolve_drug_structures`` fails on a pair of records of one skeleton that no rule decides. Decide it here:
in ``SAME_DRUG`` if the datasets mean one drug (the key moves onto the value), in ``DISTINCT_DRUGS`` if
they are different drugs. Every entry names the two records and the reason.
"""

#: ``{CID: CID of the same drug}``; the key's drug ID is replaced by the value's.
SAME_DRUG: dict[str, str] = {
    # CTRPv2 "lovastatin" is drawn as the hydroxy acid without stereo; CTRPv1 lists the same compound as
    # "lovastatin acid" with stereo. The lactone (PRISM, BeatAML2) is a different skeleton and stays apart.
    "3565209": "64727",
    # CTRPv2 names HMN-214 only by its Broad ID, BRD-K70511574, which PRISM registers as HMN-214.
    "54143018": "9888590",
}

#: Pairs of CIDs that are different drugs although they share a skeleton.
DISTINCT_DRUGS: frozenset[frozenset[str]] = frozenset(
    {
        # Racemic nutlin-3 (CCLE pins it in mapping/overrides.py; CTRP draws it without stereo) and its active
        # enantiomer nutlin-3a, about twice as potent. PubChem resolves "nutlin-3" to nutlin-3a.
        frozenset({"216345", "11433190"}),
        # PRISM screens racemic atenolol ("atenolol-(+/-)") and (S)-atenolol ("atenolol-(-)") as two compounds.
        frozenset({"2249", "175540"}),
    }
)
