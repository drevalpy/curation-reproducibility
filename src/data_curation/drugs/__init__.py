"""Drug identity and classification.

Two concerns, in pipeline order:

- ``mapping``: resolve each dataset's native drug identifiers to PubChem CIDs,
  which is what merges the same compound across datasets and across repeat
  screens. Unresolvable drugs keep a dataset-prefixed pseudo-ID so their
  measurements are never dropped, and fixed-ratio combinations keep one by
  design, since a mixture has no single CID. ``resolve_structures`` then merges
  the CIDs of one drug (one InChIKey, a salt and its free base, a drawing without
  stereo and the record the dataset's name resolves to; see ``identity``).
- ``ontology``: annotate those drugs from public, externally maintained sources
  (Probes & Drugs, the Drug Repurposing Hub, ChEBI, NCI Thesaurus, PubChem, HGNC)
  and from the datasets' own compound tables. No vocabulary is invented here; the
  few hand-made annotations in ``mapping/annotations.py`` use the Hub's.

``annotate_drugs`` is a single global stage rather than per dataset: the datasets
overlap heavily, so every distinct drug is annotated once into a central
dictionary that ``assembly`` merges onto each response modality.
"""
