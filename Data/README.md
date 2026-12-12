# Hero Dataset data

**[Hero Dataset v1.1.0](https://doi.org/10.5281/zenodo.25135970)** adds the original CompMix-IR split to each of the 500 questions. Questions, answers, evidence references, annotations, and corpus records are unchanged from [v1.0.0](https://doi.org/10.5281/zenodo.24781138). The dataset contains 245 movie questions, 255 TV series questions, 665 answer items, and 2,291 golden evidence uses.

The dataset and on-disk schema version is `1.1.0`. KG identity uses `canonical-v1`. Future compatible corrections will use `1.1.x`, compatible additions `1.x`, and breaking schema or benchmark changes a new major version.

## Source snapshots

- **English Wikipedia** — Tables and infoboxes come from the 20 March 2025 Wikimedia Enterprise HTML export for the main namespace (`enwiki-NS0-20250320-ENTERPRISE-HTML.json.tar.gz`).
- **Wikidata** — We recovered historical entity revisions using an exclusive cutoff of `2025-03-20T00:00:00Z` (UTC). The latest eligible revision time was `2025-03-19T23:59:59Z`.

The snapshot dates describe source selection. Individual revisions may be older. To inspect the source for a specific record, look up its `source_record_id` in `evidence_annotations.jsonl` and follow the revision links in `upstream`.

## Download and installation

All three archives are available on [Zenodo](https://zenodo.org/records/25135970). If v1.0.0 is already installed, run only the following command from the v1.1.0 repository root.

```bash
gzip -dc Data/releases/v1.1.0/qa_pairs.jsonl.gz > Data/qa_pairs.jsonl
```

Use a fresh evaluation output directory after upgrading because the QA file fingerprint changes.

| Download | Local destination |
| --- | --- |
| [qa_pairs.jsonl.gz](https://zenodo.org/records/25135970/files/qa_pairs.jsonl.gz?download=1) | Decompress to `Data/qa_pairs.jsonl` |
| [evidence_annotations.jsonl.gz](https://zenodo.org/records/25135970/files/evidence_annotations.jsonl.gz?download=1) | Decompress to `Data/evidence_annotations.jsonl` |
| [data_repository.tar.gz](https://zenodo.org/records/25135970/files/data_repository.tar.gz?download=1) | Extract into `Data/` |

From the repository root, download and extract the files:

```bash
mkdir -p Data outputs/downloads/v1.1.0
curl --fail --location --output outputs/downloads/v1.1.0/qa_pairs.jsonl.gz 'https://zenodo.org/records/25135970/files/qa_pairs.jsonl.gz?download=1'
curl --fail --location --output outputs/downloads/v1.1.0/evidence_annotations.jsonl.gz \
  'https://zenodo.org/records/25135970/files/evidence_annotations.jsonl.gz?download=1'
curl --fail --location --output outputs/downloads/v1.1.0/data_repository.tar.gz \
  'https://zenodo.org/records/25135970/files/data_repository.tar.gz?download=1'
(cd outputs/downloads/v1.1.0 && sha256sum -c ../../../Data/releases/v1.1.0/SHA256SUMS)
gzip -dc outputs/downloads/v1.1.0/qa_pairs.jsonl.gz > Data/qa_pairs.jsonl
gzip -dc outputs/downloads/v1.1.0/evidence_annotations.jsonl.gz > Data/evidence_annotations.jsonl
tar -xzf outputs/downloads/v1.1.0/data_repository.tar.gz -C Data
```

QA and annotations must be JSONL files after decompression. The tar archive already contains its `data_repository/` directory, so extract it into `Data/` rather than `Data/data_repository/`.

## Local paths

All JSONL files use UTF-8 with one JSON object per line. The versioned QA archive is included in Git. Extracted files and the two large archives remain local. `configs/runtime.yml` defaults to this `Data/` directory; custom roots must contain the same relative layout:

```text
Data/
├── README.md
├── LICENSE.md
├── qa_pairs.jsonl
├── evidence_annotations.jsonl
└── data_repository/
    ├── kg.jsonl
    ├── tables.jsonl
    └── infoboxes.jsonl
```

The five JSONL files must be installed together. The corpus archive contains `data_repository/kg.jsonl`, `tables.jsonl`, and `infoboxes.jsonl`.

## Questions and answers: `qa_pairs.jsonl`

There is one row per question:

| Field | Meaning |
| --- | --- |
| `question_id` | Unique string; IDs need not be consecutive |
| `question` | Final rewritten question |
| `answers` | Nonempty confirmed-answer array; each item has string `id` and `label` |
| `domain` | `movies` or `tvseries` |
| `source_split` | Original CompMix-IR split, one of `train`, `dev`, or `test` |
| `evidence_refs` | Exact references to this question's confirmed golden units |

The `source_split` field records provenance only. We matched each `question_id`, including rewritten questions, to the original CompMix [train](https://qa.mpi-inf.mpg.de/compmix/train_set.json), [dev](https://qa.mpi-inf.mpg.de/compmix/dev_set.json), or [test](https://qa.mpi-inf.mpg.de/compmix/test_set.json) file used for the CompMix-IR split definitions. Of the 500 questions, 272 originate from train, 82 from dev, and 146 from test. Selecting dev and test yields 228 questions. These labels do not define training data for Hero Dataset or guarantee that a model has never seen a question. Keep them out of model inputs.

Answer `id` is empty and confirmed answer text is stored in `label`. KG references are the `kg:sha256:…` record IDs themselves. Each identifies exactly one canonical statement, and references within a question are unique. Table and infobox references identify the annotated row, field, or complete source through their selectors.

Resolve each `evidence_refs` value through `gold_units[].ref` in the annotation file, then use that row's `repository_file` and `source_record_id` to locate content. Evidence content is not duplicated in QA. Methods use question text and domain as inputs and index corpus content only. Gold answers, QA references, annotation selectors, and collection labels must not enter retrieval documents or generation prompts.

## Data repository

| File | Type label | Record ID field | Retrieval record |
| --- | --- | --- | --- |
| `data_repository/kg.jsonl` | `kb` | `record_uid` | One complete canonical statement |
| `data_repository/tables.jsonl` | `table` | `evidence_id` | One complete table |
| `data_repository/infoboxes.jsonl` | `info` | `evidence_id` | One complete infobox |

### KG identity and provenance

Each KG line contains exactly one subject–relation–value statement and all of its qualifiers. Multiple facts about one entity are separate records, including different relations and different qualified values of the same relation.

The `record_uid` has the form `kg:sha256:<64 lowercase hexadecimal characters>`. Its canonical content key contains the subject ID, the complete typed raw main snak, and the complete typed raw qualifier snaks. Property/qualifier ordering and duplicate qualifier snaks are normalized so these alone do not create a different identity. Value precision, units, bounds, calendar, language, and snak type remain meaningful. Canonical equality is narrower than semantic equivalence: different qualifier sets or typed values can produce different records even when they support the same answer.

GUIDs, snak hash metadata, rank, revision, references, display labels, and source parent IDs do not enter the content hash. They remain provenance, so copies of the same fact cannot evade deduplication merely through different source identities or metadata. `upstream.occurrences` retains the source parent ID, target position, source metadata, and original raw fields for every occurrence, including rank and revision differences. Deduplication does not establish that every retained occurrence is a current, preferred, or independently verified fact.

### Tables and infoboxes

These records are complete sources with stable IDs, including URL encoding and suffixes such as `@occ`:

- **Tables:** preserve page/revision and section context, layered `header`, all `rows`, cell lists/links, and processed spans. Do not expand spans again or merge equal-text rows.
- **Infoboxes:** preserve ordered `rows`, repeated fields, headings, image captions, list boundaries, and links. Converting fields to a dictionary loses occurrences and context.

Existing recovery metadata and entity bindings are not golden labels. Upstream URLs alone do not reproduce byte-identical extraction, span/header handling, list/link parsing, type conversion, or recovery rules.

## Evidence annotation: `evidence_annotations.jsonl`

There is one annotation row per record in the evidence pool:

| Field | Meaning |
| --- | --- |
| `source_record_id` | Corpus record ID |
| `source_type` | `kb`, `table`, or `info` |
| `repository_file` | Corpus path relative to `Data/` |
| `collection` | `golden_evidence`, `distractor_1`, `distractor_2`, or `distractor_3` |
| `upstream` | Source provenance, including all merged KG occurrences |
| `gold_units` | Exact confirmed golden units; empty for distractors |
| `gold_units[].ref` | Exact value used by QA `evidence_refs` |
| `gold_units[].selector` | Unit identity or position within the corpus record |

For a Golden KG record, `gold_units` contains one unit, its `ref` equals `source_record_id`, and its selector is `{"unit":"statement"}`. A KG record classified as Golden is itself the complete golden unit. That label does not imply relevance to every question.

Table/infobox selectors are positional and zero-based:

| Evidence unit | Selector |
| --- | --- |
| Complete KG statement | `{"unit":"statement"}` |
| Table data row | `{"unit":"table_row","row_index":2,"whole_table":false}` |
| Complete table | `{"unit":"whole_table","whole_table":true}` |
| Infobox field | `{"unit":"infobox_field","field":"Language","field_occurrence":0,"row_index":15}` |
| Infobox image-caption row | `{"unit":"infobox_row","row_index":0}` |

Table `row_index` addresses `rows`, excluding separately stored headers. Infobox `field_occurrence` counts repeated equal field names in original order; an optional field `row_index` must agree with its stored row identity. For `infobox_row`, the selected row has `row_type="image_caption"`.

A manually assigned table/infobox reference may not embed its parent ID; use the annotation's `source_record_id` instead of splitting the reference. Only units in `gold_units` are confirmed golden. Classifying a complete table or infobox as `golden_evidence` does not label its other content golden. The schema does not state which units are jointly necessary, interchangeable, or sufficient on their own.

## Collections and assignment boundary

**Distractor evidence** is the union of `distractor_1`, `distractor_2`, and `distractor_3`, which correspond to $E_1$, $E_2$, and $E_3$ in the paper, respectively. The **evidence pool** is the union of Golden Evidence and all three distractor collections. Membership is global: absence from one question's references does not make a record a negative for that question.

KG assignment follows canonical content deduplication:

1. The union of exact QA KG references determines Golden Evidence. Selecting a fact in one question makes its canonical record globally Golden.
2. Distractor 1 includes model-proposed candidates not selected as support during human review, including unselected statements within a source record that also contains confirmed Golden support. The global Golden set takes priority: a fact confirmed for any question stays Golden even when it has an unselected occurrence elsewhere.
3. Remaining facts are assigned from eligible candidate occurrences in priority order `distractor_1`, then `distractor_2`, then `distractor_3`. One canonical record receives one collection label even if it has multiple source occurrences.

The resulting KG collections are disjoint by canonical statement content, not merely by GUID or source parent ID. Each table/infobox has one global collection label and precise selectors for its confirmed Golden units. To build a difficulty variant, select annotation rows by `collection` and filter corpus records by ID; do not append duplicate sources. Report included collections because a subset changes the retrieval environment.

The release has the following record counts:

| Collection | Atomic KG | Complete tables | Complete infoboxes | Total records |
| --- | ---: | ---: | ---: | ---: |
| `golden_evidence` | 761 | 580 | 406 | 1,747 |
| `distractor_1` | 190 | 40 | 34 | 264 |
| `distractor_2` | 11,368 | 5,431 | 5,652 | 22,451 |
| `distractor_3` | 138,296 | 11,770 | 15,828 | 165,894 |
| **Evidence pool** | **150,615** | **17,821** | **21,920** | **190,356** |

Exact content disjointness does not prove that distractors are semantically unrelated or never support an answer. Qualifier variants, equivalent relations, and cross-format facts can still be relevant. Model screening is not exhaustive human validation; Golden labels record confirmed support without claiming exhaustive relevance judgments.

### Candidate construction

Candidate screening operates on complete source records. KG statements are then canonicalized and assigned using the global collection priorities above:

- **Distractor 1:** automatic annotation candidates not selected as support during human review.
- **Distractor 2:** BGE-M3 retrieves the top 100 chunks per rewritten question; complete source records are merged across 500 questions. GPT-6.1 Sol with Ultra reasoning screens the shared repository for direct, joint, or useful partial support and removes supporting source records globally.
- **Distractor 3:** exclude previously selected/supporting source records, then per question uniformly sample 500 chunks without replacement with cosine similarity strictly below 0.3 and seed `20261126`. Restore complete source records, merge duplicates, and apply the same screening and global removal.

Screening uses final questions and confirmed answers. Background repeated in a question is not removed on that basis alone.

## Evaluation and licensing

Serialization and embedding indexes must use the installed corpus and its record IDs. See [evaluation](../evaluation/README.md) for submission formats and metric definitions, and [data licensing](LICENSE.md) for licensing notices.
