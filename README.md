# data_curation

A DVC pipeline that turns nine public drug response datasets into the MuData
(`.h5mu`) files [drevalpy](https://github.com/daisybio/drevalpy) loads: CCLE,
CTRPv1, CTRPv2, GDSC1, GDSC2, BeatAML2, PDX_Bruna, PRISM_19Q4 and PRISM_20Q2, plus
the TOYv1 subsample. Each file holds the omics of every sample (transcriptomics,
methylation, mutations, CNV, proteomics, where the dataset has them) and a
`response` modality of fitted dose-response curves, whose `X` holds LN_IC50
(`uns["x_column"]`) and whose layers hold pEC50 and the other curve metrics.

## Reproduce the datasets

You need [uv](https://docs.astral.sh/uv/), [Nextflow](https://www.nextflow.io)
25.10.4 or later, and Docker.

```bash
uv sync
uv run dvc repro
```

`dvc repro` downloads every source, fits the curves and writes
`data/07_assembled/<dataset>.h5mu`. The curve fits take about 9 hours on one
machine. To spread them over a cluster, see
[Fit the curves elsewhere](#fit-the-curves-elsewhere).

The repository configures no DVC remote, so a fresh clone rebuilds everything from
the public sources. To keep the outputs, add your own remote with
`dvc remote add --local -d storage s3://<bucket>/<prefix>`.

One source has no download stage. cancerrxgene.org no longer serves the GDSC1000
expression and methylation files, so they are tracked with `dvc add`
(`data/01_raw/gdsc/<kind>.dvc`) and kept in the DVC remote. Without a remote that
holds them, fetch them before `dvc repro`; the pinned hashes check that the
Internet Archive and GEO still serve the same files:

```bash
uv run data-curation omics download-shared gdsc
```

## Where the data goes

Each step writes to its own numbered directory and reads only from lower-numbered
ones. `src/data_curation/core/layout.py` defines every path.

```text
data/
  01_raw/          downloads
  02_omics/        processed transcriptomics, methylation, mutations, CNV and proteomics
  03_drugs/        drug mapping, canonical structures and the drug ontology
  04_response/     wells/ -> curves/ -> harmonized/
  06_samples/      sample metadata
  07_assembled/    the final <dataset>.h5mu files
  08_reports/      data_summary.html and the drug structure check
  cache/           untracked: one Nextflow launch directory per dataset
```

Every DVC stage runs one `data-curation` command. Run `uv run data-curation --help`
to list them.

## Fit the curves

Response curation has three stages per dataset:

| Stage | Output | Runtime |
| --- | --- | --- |
| `prepare_viability@<dataset>` | `data/04_response/wells/<dataset>.parquet` | minutes |
| `fit_curves@<dataset>` | `data/04_response/curves/<dataset>.h5ad` | hours |
| `harmonize_response@<dataset>` | `data/04_response/harmonized/<dataset>.h5ad` | minutes |

`prepare_viability` writes one row per well and keeps the dataset's own sample and
drug identifiers. `fit_curves` fits those wells with CurveCurator, which ignores
what the labels mean. `harmonize_response` then renames both axes to the
identifiers drevalpy expects. Because of this split, a change to identifier mapping
never invalidates a fit.

`fit_curves` runs the [drevalpy/curate](https://github.com/drevalpy/curate)
Nextflow pipeline:

```bash
nextflow run drevalpy/curate -r <execution.revision> -latest \
	--input data/04_response/wells/<dataset>.parquet --replicate_fits ... -resume
```

The pipeline's `--min_concentrations` (formerly `--min_doses`) is set from
`replicates.min_concentrations` in `config/processing.yaml`.

`execution.revision` in `config/processing.yaml` pins a commit of drevalpy/curate,
and that commit pins the container with drevalpy and CurveCurator. The revision is
a DVC param, so changing it marks every fit stale. To try a pipeline change, push
it to drevalpy/curate and pin its commit.

The pipeline cuts each dataset into chunks of at most
`execution.max_curves_per_job` curves and fits each chunk as a single-core task.
Every run passes `-resume`, so a rerun refits only the chunks whose curves changed.
OpenBLAS is pinned to its Haswell kernels and runs single-threaded. The same chunk
therefore fits the same on any x86-64 CPU with AVX2.

### Fit the curves elsewhere

`execution.backend`, or the environment variable `DATA_CURATION_BACKEND`, picks
the Nextflow config in `config/nextflow/`. The backend decides where tasks run,
never what they compute, so it is not a DVC param.

| Backend | Runs tasks | Container |
| --- | --- | --- |
| `local` (default) | on this machine, 4 at once, in at most 12 GB | Docker |
| `slurm` | as SLURM jobs in the `shared-cpu` partition | Apptainer |
| `aws_batch` | as AWS Batch jobs | Docker, with Fusion added by Wave |

To fit on AWS Batch, set the queues and the S3 work directory:

```bash
export DATA_CURATION_AWS_QUEUE=<queue>               # chunk fits; 2 vCPU and 8 GB suffice
export DATA_CURATION_AWS_LARGE_QUEUE=<queue>         # planning and collecting, 16 GB or more
export DATA_CURATION_AWS_WORKDIR=s3://<bucket>/nextflow/work
DATA_CURATION_BACKEND=aws_batch uv run dvc repro
```

`DATA_CURATION_AWS_LARGE_QUEUE` defaults to `DATA_CURATION_AWS_QUEUE`. The region
comes from your AWS configuration. The Batch instance role needs read and write
access to the work directory.

## Samples

Every `.h5mu` indexes `obs` and every modality by `sample_id`:

| Datasets | `sample_id` | Extra `obs` columns |
| --- | --- | --- |
| CCLE, CTRPv1, CTRPv2, GDSC1, GDSC2, PRISM_19Q4, PRISM_20Q2, TOYv1 | Cellosaurus accession | `tissue`, `cellosaurus_id`, `cell_line_name` |
| PDX_Bruna | PDX model ID | `tissue` |
| BeatAML2 | patient sample ID (dbGaP subject) | `tissue` |

## Omics sources

As in drevalpy v1 ([preprocess_drp_data](https://github.com/daisybio/preprocess_drp_data)),
methylation comes from each screen's own omics release, and mutations, CNV and
proteomics from [Cell Model Passports](https://cellmodelpassports.sanger.ac.uk/downloads)
for all five cell-line screens. Gene expression is RNA-seq for every cell-line screen:
the Broad's CCLE release for the CCLE screens, and the Cell Model Passports RNA-seq for
GDSC1 and GDSC2, which also keep GDSC's own microarray as a second modality,
`gene_expression_microarray`. `config/sources.yaml` pins every file; each dataset names
its sources in its `omics` mapping.

| Datasets | Gene expression | Methylation |
| --- | --- | --- |
| GDSC1, GDSC2 | Cell Model Passports RNA-seq (`rnaseq_merged`, Sanger and Broad lines), log2(TPM+1), RSEM expected counts as a layer; `gene_expression_microarray`: GDSC1000 RMA-normalised microarray, log2 (`log2_rma`) | GDSC1000 Illumina 450K beta values per CpG island |
| CCLE, CTRPv1, CTRPv2 | CCLE 2019 RNA-seq (Broad), log2(TPM+1), read counts as a layer | CCLE 2019 RRBS beta values of the TSS CpG clusters |
| PRISM_19Q4, PRISM_20Q2 | DepMap 19Q4 / 20Q2 `CCLE_expression.csv`, log2(TPM+1) | as CCLE |
| PDX_Bruna, BeatAML2 | their own release | none |

The two methylation platforms share one feature space, the GDSC CpG islands
(`chr9:138852639-138853439`), which drevalpy's `methylation_intersection` gene
list names. Each island takes the CCLE cluster that overlaps it most, ties going
to the higher coverage; clusters shorter than 200 bp or on chrX/chrY are dropped.
The CCLE release and the GDSC microarray predate many HGNC renames (`AARS` is now
`AARS1`), so a gene whose own symbol is out of date takes the Cell Model Passports
symbol of its Ensembl ID (CCLE) or HGNC accession (GDSC), from the pinned CMP gene
annotation; the CMP RNA-seq carries CMP's symbols already.
This puts expression on the gene names of the CMP omics and of drevalpy's gene
lists. CCLE also keeps the annotated genes its counts file lacks, with missing counts.

Missing beta values are filled with 0.0, as in v1; `uns["missing_fraction"]` of the
`methylation` modality records how many were. Gene expression is log2(TPM+1)
in every cell-line screen, but from two quantifications (CMP's and the Broad's), so
cross-study models should still standardize it per dataset. The microarray is on its
own scale.

## Replicates

A replicate is one dose series of a sample and a drug on one plate. The `response`
modality holds one pooled curve per sample and drug, fitted on all of its eligible series.
It also holds every series fitted on its own, in `response.uns["replicate_fits"]`,
one row per series. Series with fewer than 4 distinct concentrations
(`replicates.min_concentrations` in `config/processing.yaml`) are not fitted and
stay in the table with status `too_few_doses`.

Replicates form a hierarchy, from the top: the `screen` (a campaign or batch), the
`culture` (one independently seeded culture of a sample), the `plate`, and the series
itself. Series within one culture are technical replicates. Different cultures of the
same pair are biological replicates. `date` is the day the culture was seeded or the
experiment ran. The assay conditions `assay`, `duration_h` (exposure in hours) and
`seeding_density` (cells per well) are carried per series. A level the dataset does
not record stays empty.

| Dataset | `screen` | `culture` | `plate` | `date` | Conditions |
| --- | --- | --- | --- | --- | --- |
| GDSC1, GDSC2 | `RESEARCH_PROJECT` | cell line stock (`CELL_ID`) seeded on one day | `BARCODE` | the seeding day (UK time) | CellTiter-Glo only where `ASSAY` is `Glo`; 72 h where `DURATION` is 3 (days); `SEEDING_DENSITY` |
| CTRPv2 | `run_id` | `experiment_id` | `assay_plate_barcode` | earliest `experiment_date` | CellTiter-Glo, 72 h, `cells_per_well` |
| PRISM_19Q4, PRISM_20Q2 | `screen_id` | `compound_plate` and cell-line pool | `detection_plate` | empty | PRISM assay, 120 h, 1,250 cells |
| BeatAML2 | empty | run and specimen | run, panel and plate number | empty | MTS, 72 h, 10,000 cells |
| PDX_Bruna | empty | the PDTC `ID` | `BARCODE` | empty | CellTiter-Glo, 144 h, density empty |
| CCLE, CTRPv1 | empty | empty | empty | empty | CTRPv1 only: CellTiter-Glo, 72 h |

CCLE and CTRPv1 publish aggregated series, so every pair is a single series with no
hierarchy. BeatAML2 and PDX_Bruna have no screen or date column. PRISM has no date,
and its culture is inferred: the data names the compound plate and the cell-line pool,
and the culture is their combination. Some raw codes could not be checked against a
publication and are kept raw rather than interpreted: GDSC1's assay codes `a` and `s`
(the assay stays empty, the code is kept in `ASSAY_CODE`), GDSC2's `DURATION` of 4
(the duration stays empty), BeatAML2's `time_of_read`, and the PRISM triplicate culture.

The columns of `replicate_fits`, in order:

| Column | Meaning |
| --- | --- |
| `sample_id`, `pubchem_id` | the identifiers of the response `obs` and `var` |
| `native_sample`, `native_drug` | the dataset's own identifiers |
| `replicate`, `series_key` | the series' number within its pair and its label |
| `screen`, `culture`, `plate`, `date` | the series' place in the hierarchy |
| `biological_replicate`, `technical_replicate` | one number per culture of the pair, and one per series within its culture, numbered per canonical pair (below) |
| `assay`, `duration_h`, `seeding_density` | the assay conditions |
| `n_doses` | the number of distinct concentrations |
| `in_pooled_fit` | whether the series entered the pooled fit of its pair |
| `source` | `replicate` for its own fit. `pooled` if the pair has a single series, copied from the pooled curve. |
| `status` | `fitted`, `fit_failed` or `too_few_doses` |
| `pEC50` to `auc_error` | the curve metrics of the response modality, including the ranges and `cov_*`, NaN unless fitted (`min_concentration` and `max_concentration` are always set) |
| `AUC_harmonized`, `AUC_harmonized_error` | the series' curve over its drug's harmonized range (below), so a series and its pooled curve share one range |
| further columns | the dataset's per-series metadata |

In this table `ic50_range` is text (`below`, `within`, `above`); the response layer holds its code.

drevalpy/curate numbers `replicate`, `biological_replicate` and `technical_replicate` per
native pair. Where several native IDs map onto one canonical pair (a compound GDSC screened
under two drug IDs, a cell line listed twice), `harmonize_response` renumbers them per
canonical pair with the same rules, so one `biological_replicate` is one culture: a
`culture` label of one native sample, or a native pair where the dataset records no culture.
Two native drugs tested on one culture are technical replicates of each other. Pairs of a
single native sample and drug keep curate's numbers.

### Response layers

Besides `pEC50`, `EC50`, `IC50`, `LN_IC50` and the goodness-of-fit metrics, the
`response` layers hold:

| Layer | Meaning |
| --- | --- |
| `min_concentration`, `max_concentration` | the tested concentration range in µM, the widest over the pair's eligible series |
| `ic50_range` | whether the IC50 is censored by the range: -1 below the lowest tested concentration, 0 within the range, 1 above the highest. Defined for every fitted curve, also where the IC50 is NaN because the curve never reaches 50%. |
| `ln_ic50_error`, `auc_error` | delta-method standard errors of `LN_IC50` and the AUC |
| `pec50_error`, `slope_error`, `front_error`, `back_error` | the standard errors of the four curve parameters |
| `cov_pec50_slope`, `cov_pec50_front`, `cov_pec50_back`, `cov_slope_front`, `cov_slope_back`, `cov_front_back` | the off-diagonal parameter covariances; the diagonal is the square of the `*_error` layers |
| `n_series`, `n_cultures`, `n_plates`, `n_screens` | how many eligible series, and distinct cultures, plates and screens among them, each pooled curve was fitted from; NaN where the dataset records no such level |
| `AUC_harmonized`, `AUC_harmonized_error` | the AUC of every curve of a drug over one range, and its delta-method standard error |

`AUC` integrates each curve over its own tested range, and screens of one dataset test a
drug over different ranges (only 5% of CTRPv2's drugs have a single range). `AUC_harmonized`
integrates every curve of a drug from the median of its curves' `min_concentration` to the
median of their `max_concentration`, recorded in the drug columns `auc_harmonized_low` and
`auc_harmonized_high` (µM). For a drug tested over one range it equals `AUC`. A curve tested
over a narrower range is extended along its fit, and its error grows with the extension.
`harmonize_response` computes these fields from the stored fits, after the native drug IDs
have collapsed onto PubChem CIDs, so the range is per PubChem drug and no curve is refitted
(`drevalpy.data.add_harmonized_auc`). `drevalpy.data.concat` drops them, since each
dataset's range is its own, and adds `AUC_shared` over a range every input tested.

`harmonize_response` refuses curves without the `min_concentration` layer: they were
fitted by an older drevalpy/curate and `fit_curves@<dataset>` has to be re-run.

## Curation decisions

### Repeat screens of one drug collapse into one entry

GDSC1 maps 402 native drug IDs onto 378 PubChem CIDs, and GDSC2 maps 294 onto 285.
These are repeat screens of the same compound. When several native entries land on
one cell, `harmonize_response` keeps one value by these rules, in order:

1. Prefer a fitted value over a missing one.
2. Prefer the higher `signal_quality`.
3. Prefer the lower `RMSE`.
4. Prefer the lexicographically smaller native identifier.

The surviving entry lists its sources in `native_ids`.

### CCLE activity becomes viability

CCLE's response comes from table S11 of
[Barretina et al. 2012](https://doi.org/10.1038/nature11003). Its activity is the
percent change in growth relative to the untreated control, not viability.
`activity / 100 + 1` converts it to the fractional viability of the other datasets,
clipped at zero. Values above 1 stay as they are.

### Each drug has one ID and one SMILES

Drugs are keyed by PubChem CID. CIDs with the same InChIKey are one molecule and
map onto the lowest CID. Every drug carries its isomeric PubChem SMILES,
canonicalized with RDKit. A drug PubChem can't resolve keeps a dataset-prefixed
pseudo-ID, such as `GDSC_1195`, and the study's SMILES. The
`check_drug_structures` stage fails if a drug ID has two SMILES or an InChIKey has
two IDs.

Two more kinds of records are one drug, and `resolve_drug_structures` merges them
(`drugs/identity.py`); `identity_rule` in `structures.parquet` records why a drug ID
moved:

- **Salts.** A salt moves onto its free base (`Afuresertib hydrochloride` onto
  afuresertib). Only inert counter-ions and solvents are stripped (chloride, mesylate,
  phosphate, sodium, water, ...); a metal or a second drug never is. The datasets dose in
  µM, so the counter-ion changes nothing.
- **One name.** Records of one skeleton, ignoring stereo and tautomerism, that the
  datasets call by the same name are one drug, under the record PubChem resolves the name
  to: CTRP's SN-38 drawn without stereo, the keto and enol records of PAC-1.
- **Missing stereo.** A record that leaves stereo undefined where another record of the
  same skeleton defines it moves onto that record if PubChem resolves the dataset's name
  to it. If the name resolves to the undefined record itself, the two are different drugs:
  `1-methyl-DL-tryptophan` stays apart from indoximod, norgestrel from levonorgestrel.

A pair of records of one skeleton that neither rule decides fails the stage; decide it
in `drugs/mapping/equivalences.py` (racemic nutlin-3 and nutlin-3a, for example, stay
two drugs). The name lookups are cached in `data/03_drugs/pubchem_names_cache.json`.

PRISM lists several registered structures per compound. PRISM drugs are looked up
by name first. The structures confirm the name's CID or, if none matches, replace
it.

Combinations in CTRPv2 (49 fixed-ratio mixtures), PDX_Bruna (1) and GDSC1 (the two
BAY-MPS1 + paclitaxel arms) always keep a pseudo-ID. The columns `is_combination`,
`n_components` and `component_pubchem_ids` describe them. A `+` inside an optical
rotation, as in PRISM's `JQ1-(+)`, is not a combination.

A curated override in `drugs/mapping/overrides.py` replaces the PubChem lookup of its
name, so it also corrects wrong hits, such as PDX_Bruna's misspelled `Gemcitibine` or the
CTRPv2 carboplatin SMILES that lacks its ammine ligands. A name PubChem does not know is
retried as its bare NCI number (`123829` as `NSC123829`) and as the parts of a synonym
list (`Brivanib, BMS-540215`). Names that state a concentration, such as GDSC's
`Bleomycin (50 uM)`, stay apart from the compound.

### Drugs are annotated from public ontologies

The `var` of the `response` modality carries drug classes from these sources:

| Source | Contributes | Version | License |
| --- | --- | --- | --- |
| [Probes & Drugs](https://www.probes-drugs.org/) | curated primary target, its mechanism, Guide to Pharmacology target families | 01.2026 | CC BY-SA 4.0 |
| [Drug Repurposing Hub](https://repo-hub.broadinstitute.org/repurposing) | mechanism-of-action class, targets | 2020-03-24 | non-commercial use only |
| the datasets' compound tables (PRISM, CTRP, GDSC) | targets, PRISM's mechanism class, GDSC's pathway, target descriptions | as downloaded | as the dataset |
| [HGNC](https://www.genenames.org/) | gene symbols for the datasets' target names (`RSK2` is `RPS6KA3`) | 2026-12-01 | CC0 |
| `drugs/mapping/annotations.py` | targets and mechanism class of a few well-known compounds no source covers, each with its reference | | |
| [ChEBI](https://www.ebi.ac.uk/chebi/) | therapeutic roles | rel252 | CC BY 4.0 |
| [NCI Thesaurus](https://evs.nci.nih.gov/) | oncology drug classes | 26.07d | CC BY 4.0 |
| [PubChem](https://pubchem.ncbi.nlm.nih.gov/) | synonyms, ChEBI and NCIt cross-references | retrieved at build time, cached | public domain |

The grouping columns, from coarse to fine, are `drug_role`, `ncit_branch`,
`ncit_class`, `target_pathway`, `target_class_l1` to `target_class_l5`, `moa_class` and
`target_gene`. A value no source provides is the string `unknown`. Of the 2304 drugs, 71% get a target
class, 81% a target list, 73% a mechanism class and 42% a therapeutic role.

`annotation_status` sums up what is known about a drug:

| Value | Meaning | Drugs |
| --- | --- | --- |
| `annotated` | a target, mechanism class, therapeutic role or NCIt class | 2055 |
| `dataset_text_only` | only a dataset's free-text target or GDSC's pathway | 61 |
| `undisclosed` | nothing, and known only by a screening code (a pseudo-ID, Broad ID or NSC number), so no public source can describe it | 90 |
| `unannotated` | nothing, although the drug has a public name | 46 |
| `combination` | a fixed-ratio mixture | 52 |

Probes & Drugs' target wins where it has one. Otherwise `target_gene_all` lists the
targets of the first of the Repurposing Hub, PRISM, CTRP and GDSC that names human
genes. Their target names are resolved to HGNC symbols first: GDSC writes proteins
(`RSK2`, `PI3Kalpha`, `SETD8`), and an alias that names a family (`HDAC`, `JNK`) resolves
to nothing rather than to one member. `target_gene` is then set only if that list has a
single gene, and `target_class_l1` to `l5` only as deep as all of its genes Probes &
Drugs classifies agree.
`target_source` names the source of the target columns and `annotation_source` every
source that contributed. `target_class_l1` to `l5` are the Guide to Pharmacology
families: the Probes & Drugs export heads them `ChEMBL [LEVEL n]`, and heads ChEMBL's
own classification `GTOPDB`. Every drug is also looked up under its standardized parent,
so a salt takes its free base's annotation, and a drug PubChem links to no NCIt concept
is matched to one by name.

`drug_name` prefers the datasets' names: PubChem's first synonym is kept only when a
dataset uses it too or no dataset name is usable, so CAS numbers, registry IDs and
other drugs' names give way to `AR-12` or `Y-27632`. Screening-library and vendor IDs
(`NCI60_001048`, `CBKinase1_008869`, `orb1224165`), InChIKeys, SMILES strings and CAS
index names count as identifiers, so a drug known only by a code is named by the
dataset's Broad ID or NSC number instead. An INN from PubChem is not replaced
by the development code a screen used. Two drug IDs never share a name; the one more
datasets screen keeps it and the other gets its ID appended, `SN-38 (4014291)`. See
`drugs/mapping/names.py` for the rule. PubChem's synonym lists are cached in
`data/03_drugs/pubchem_synonyms_cache.json`, so a re-run names drugs the same way.

If more than 5% of the PubChem lookups in a stage fail, the stage fails. The
failures are written to `data/03_drugs/pubchem_failures.tsv` and to
`data/03_drugs/mapping/<dataset>_pubchem_failures.tsv`.

### Attribution

Probes & Drugs is licensed CC BY-SA 4.0, so `ontology.parquet` and the `var`
columns derived from it are share-alike. The Drug Repurposing Hub's data are provided
for non-commercial use only, which extends to `moa_class` and the target columns where
`target_source` is `RepurposingHub`; cite Corsello et al., Nat Med 2017,
[doi:10.1038/nm.4306](https://doi.org/10.1038/nm.4306). Keep this section when you
redistribute those files.

## Curate your own dataset

A dataset whose raw data cannot be public can still be curated with this
pipeline. Your own code writes five Parquet files, and a separate repository
runs the public stages on them through the `data-curation` commands. The
contract is defined and checked in `src/data_curation/core/standard.py`; call
`standard.validate(kind, frame)` before you write each file.

| File | Directory | One row per | Columns |
| --- | --- | --- | --- |
| `wells.parquet` | `data/01_raw/response/<dataset>/` | well | `sample`, `drug`, `concentration` (µM), `intensity` (viability relative to the untreated control), optional `culture` (biological replicate, formerly `experiment`), `replicate` (technical replicate), `screen`, `plate`, `date` (`YYYY-MM-DD`), `position`, `assay`, `duration_h` (hours), `seeding_density` (cells per well), and any metadata |
| `published.parquet` (optional) | same | published fit | `sample`, `drug` and numeric metrics, each becoming the response layer `<metric>_published` |
| `drugs.parquet` | same | drug | `drug`, `drug_name` for the PubChem lookup, optional `pubchem_id` and `smiles` |
| `samples.parquet` | same | sample | `sample_id`, `tissue` and further metadata |
| `expression.parquet` | `data/01_raw/transcriptomics/<dataset>/` | sample and gene | `sample_id`, `gene_symbol`, `tpm`, optional `counts` |

The dataset's block in `config/sources.yaml` selects these routes:

```yaml
datasets:
  MyScreen:
    sample_metadata: standard
    response:
      format: standard
      normalize: false # true if intensity is not yet relative to the controls
    drug_mapping:
      cid_overrides: {} # name -> PubChem CID, used instead of the lookup
      no_lookup: [] # names that are never sent to PubChem, alone or in a combination
    transcriptomics:
      format: standard
      counts_unit: counts
```

Samples keep their own identifiers as `sample_id`. Expression is processed like
the public datasets: `X` is log2(TPM+1), and genes missing in any sample are dropped.

## Publish a dataset generation

`scripts/publish_datasets_wizard.sh` walks a maintainer through publishing the
assembled files to `s3://orakl-open-source-data/drevalpy_h5mu/genN/`. It checks
and uploads each file, then prints the `available_datasets.json` entries for
drevalpy.
