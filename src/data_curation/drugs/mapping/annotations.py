"""Annotations made by hand, for well-known compounds that no annotation source covers.

``annotate_drugs`` uses an entry only where the sources leave the target list or the mechanism class empty, and
lists ``Manual`` in ``annotation_source``. Mechanism classes use the Drug Repurposing Hub's vocabulary, so a
manual entry groups with the Hub's compounds of the same class. Every entry gives its reference.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ManualAnnotation:
    """A hand-made annotation of one drug.

    Attributes:
        genes: HGNC symbols of the targets, empty if the mechanism has no single protein target.
        moa_class: Mechanism class in the Hub's vocabulary.
        reference: Where the annotation comes from.
    """

    genes: tuple[str, ...]
    moa_class: str
    reference: str


#: ``{CID: annotation}``.
MANUAL_ANNOTATIONS: dict[str, ManualAnnotation] = {
    "73707401": ManualAnnotation(("STAT3",), "STAT inhibitor", "cucurbitacin I (JSI-124); Blaskovich 2003, Cancer Res"),
    "168313307": ManualAnnotation(
        ("BCL2", "BCL2L1", "MCL1"), "BCL inhibitor", "BCL-LZH-4; CTRP: inhibitor of BCL2, BCL-xL and MCL1"
    ),
    "67291369": ManualAnnotation(("HDAC1", "HDAC2"), "HDAC inhibitor", "BRD-K61166597; CTRP: inhibitor of HDAC1/2"),
    "375860": ManualAnnotation((), "tubulin polymerization inhibitor", "CHM-1; Wang 2005, Mol Pharmacol"),
    "71760897": ManualAnnotation((), "tubulin polymerization inhibitor", "nakiterpiosin; Ito 2011, Nat Chem Biol"),
    "222154": ManualAnnotation(("ATP1A1",), "ATPase inhibitor", "proscillaridin A, a cardiac glycoside like digoxin"),
    "25113169": ManualAnnotation(
        ("IGF1R", "INSR", "ALK"), "IGF-1 inhibitor", "GSK1838705A; Sabbatini 2009, Mol Cancer Ther"
    ),
    "11503417": ManualAnnotation(
        ("BIRC2", "BIRC3", "XIAP"), "XIAP inhibitor", "LBW242, a SMAC mimetic; Weisberg 2007, Mol Cancer Ther"
    ),
    "4665": ManualAnnotation(
        ("MAPK14",), "p38 MAPK inhibitor", "the pyrazolone sold as p38 MAP Kinase Inhibitor (Calbiochem 506126)"
    ),
    "2326992": ManualAnnotation((), "AKT inhibitor", "Akt inhibitor IV (Calbiochem 124011); Kau 2003, Cancer Cell"),
    "11754711": ManualAnnotation((), "gamma secretase inhibitor", "Z-LLNle-CHO (GSI-I); GDSC: gamma-secretase"),
}
