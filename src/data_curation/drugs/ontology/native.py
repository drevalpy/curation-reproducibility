"""Read the target and mechanism annotations the screening datasets ship with their compound lists.

Each table below is already downloaded for the drug mapping; this module reads its annotation columns:

- GDSC1/GDSC2 ``compounds.csv``: ``TARGET`` (protein names or gene symbols, or a description such as
  "DNA alkylating agent") and ``TARGET_PATHWAY`` (two dozen pathway classes).
- CTRPv1 ``*informer_set*`` and CTRPv2 ``*meta.per_compound*``: ``gene_symbol_of_protein_target``
  (semicolon-separated HGNC symbols) and ``target_or_activity_of_compound`` (free text).
- PRISM ``*replicate-treatment-info*``: ``moa`` and ``target``, the Drug Repurposing Hub's annotation as the
  release shipped it, comma-separated.

Every table comes back in one shape, keyed by the ``DRUG_ID`` the drug mapping file of the dataset uses.
"""

import re

import pandas as pd
from upath import UPath

from data_curation.core.paths import find_file

#: Columns of the frame ``read_native`` returns.
COLUMNS = ["DRUG_ID", "genes", "moa_classes", "description", "pathway", "broad_id"]

#: Source families, in the order their target lists are trusted.
PRISM, CTRP, GDSC = "PRISM", "CTRP", "GDSC"
SOURCES = {"prism": PRISM, "ctrpv2": CTRP, "ctrpv1": CTRP, "gdsc": GDSC}

# CTRP notes that say why a compound was screened, not what it does.
_UNINFORMATIVE = frozenset(
    {
        "screening hit",
        "natural product",
        "product of diversity oriented synthesis",
        "product of diversity-oriented synthesis",
    }
)
_NO_PATHWAY = frozenset({"Other", "Unclassified"})
_BROAD_STEM = re.compile(r"BRD-[A-Z]\d{8}")


def _text(value: object) -> str:
    return str(value).strip() if pd.notna(value) else ""


def _split(value: object, separators: str) -> list[str]:
    return [part.strip() for part in re.split(separators, _text(value)) if part.strip()]


def broad_stem(broad_id: object) -> str:
    """``BRD-K88510285`` of ``BRD-K88510285-001-50-9``: the compound, without salt form and batch; else ""."""
    match = _BROAD_STEM.match(_text(broad_id))
    return match.group(0) if match else ""


def _informative(text: str) -> str:
    kept = [part.strip() for part in text.split(";") if part.strip() and part.strip().lower() not in _UNINFORMATIVE]
    return "; ".join(kept)


def _frame(rows: dict[str, list]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=pd.Index(COLUMNS))
    frame["DRUG_ID"] = frame["DRUG_ID"].astype(str)
    return frame.drop_duplicates("DRUG_ID").reset_index(drop=True)


def _gdsc(raw_dir: UPath) -> pd.DataFrame:
    table = pd.read_csv(str(raw_dir / "compounds.csv"))
    return _frame(
        {
            "DRUG_ID": table["DRUG_ID"].tolist(),
            "genes": [_split(value, r"[,;]") for value in table["TARGET"]],
            "moa_classes": [[] for _ in range(len(table))],
            "description": [_text(value) for value in table["TARGET"]],
            "pathway": ["" if _text(value) in _NO_PATHWAY else _text(value) for value in table["TARGET_PATHWAY"]],
            "broad_id": ["" for _ in range(len(table))],
        }
    )


def _ctrp(table: pd.DataFrame, id_column: str) -> pd.DataFrame:
    return _frame(
        {
            "DRUG_ID": [_text(value) for value in table[id_column]],
            "genes": [_split(value, r";") for value in table["gene_symbol_of_protein_target"]],
            "moa_classes": [[] for _ in range(len(table))],
            "description": [_informative(_text(value)) for value in table["target_or_activity_of_compound"]],
            "pathway": ["" for _ in range(len(table))],
            "broad_id": [broad_stem(value) for value in table["broad_cpd_id"]],
        }
    )


def _ctrpv1(raw_dir: UPath) -> pd.DataFrame:
    return _ctrp(pd.read_csv(str(find_file(raw_dir, "*informer_set*")), sep="\t"), "cpd_name")


def _ctrpv2(raw_dir: UPath) -> pd.DataFrame:
    return _ctrp(pd.read_csv(str(find_file(raw_dir, "*meta.per_compound*")), sep="\t"), "master_cpd_id")


def _prism(raw_dir: UPath) -> pd.DataFrame:
    columns = ["broad_id", "moa", "target"]
    table = pd.read_csv(str(find_file(raw_dir, "*replicate-treatment-info*")), usecols=lambda c: c in columns)
    table = table.dropna(subset=["broad_id"]).drop_duplicates("broad_id")
    return _frame(
        {
            "DRUG_ID": [_text(value) for value in table["broad_id"]],
            "genes": [_split(value, r",") for value in table["target"]],
            "moa_classes": [_split(value, r",") for value in table["moa"]],
            "description": ["" for _ in range(len(table))],
            "pathway": ["" for _ in range(len(table))],
            "broad_id": [broad_stem(value) for value in table["broad_id"]],
        }
    )


_READERS = {"gdsc": _gdsc, "ctrpv1": _ctrpv1, "ctrpv2": _ctrpv2, "prism": _prism}


def read_native(fmt: str, raw_dir: UPath) -> pd.DataFrame | None:
    """Read the annotation columns of one dataset's compound table.

    Args:
        fmt: The dataset's response format (``datasets.<name>.response.format``).
        raw_dir: The dataset's raw response directory.

    Returns:
        One row per native drug ID with ``genes`` and ``moa_classes`` (lists), ``description``,
        ``pathway`` and the ``broad_id`` stem; None for a format whose files carry no annotation.
    """
    reader = _READERS.get(fmt)
    return reader(raw_dir) if reader else None
