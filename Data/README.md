# HERO-QA data guide

**[Hero Dataset V1.1.1](https://doi.org/10.5281/zenodo.25254095)** adds 99 reviewed question–evidence links across 34 questions and removes 138 sources from $D_1$ (82 KG statements, 27 tables and 29 infoboxes). All 1,747 sources in $D_E$ remain. $D_2$ and $D_3$ are unchanged. The 245 movie questions, 255 TV series questions, 665 answer items and original CompMix-IR splits are unchanged from [v1.1.0](https://doi.org/10.5281/zenodo.25135970).

The dataset version is `1.1.1`. The on-disk format remains `1.1.0`. KG identity uses `canonical-v1`. Future compatible corrections will use `1.1.x`, compatible additions `1.x`, and breaking schema or benchmark changes a new major version.

## How to read the annotations

The three source types are knowledge graphs (KGs), tables, and infoboxes. The paper defines **data segments** as KG statements, table rows, and infobox key–value pairs.

| Concept | Meaning in the paper and release |
| --- | --- |
| QA Pairs | For each question $q$, `qa_pairs.jsonl` stores the confirmed answer set $a_q$ and references to its Golden Evidence $E_g(q)$. |
| Golden Evidence | $E_g(q)$ contains human-verified support for the answers to $q$. The union across questions is $E_g$. |
| Source record | A Wikidata statement is stored with all qualifiers. For Wikipedia, the record preserves a complete table or infobox, including context around the selected segment. |
| Evidence Annotations | `evidence_annotations.jsonl` connects references to source records and identifies the selected content within each record. |
| Golden Evidence Data | $D_E$ contains the distinct source records that hold Golden Evidence for at least one question. |
| Distractor Data | $D_1$, $D_2$, and $D_3$ contain additional records selected during benchmark construction. |
| Data Corpus | $D = D_E \cup D_1 \cup D_2 \cup D_3$ is the shared retrieval corpus in `data_repository/`. The Base Corpus $D_0$ was the larger candidate pool used during construction. |

For example, question `9` asks for the original language of *Encanto*. Its two references point to a Wikidata statement and the `Language` key–value pair in the film’s infobox. The answer set contains just **English**. The complete infobox belongs to $D_E$, but only the selected pair is annotated for this question.

Across all questions, 2,390 references resolve to 2,286 distinct evidence references associated with 1,747 source records. These identify 761 KG statements, 891 table rows, and 589 infobox key–value pairs. The remaining references identify 43 whole-table and 2 image-caption annotations. Preserve these special selectors when reading the files.

## Source snapshots

- **English Wikipedia** — Tables and infoboxes come from the 20 March 2025 Wikimedia Enterprise HTML export for the main namespace (`enwiki-NS0-20250320-ENTERPRISE-HTML.json.tar.gz`).
- **Wikidata** — We recovered historical entity revisions using an exclusive cutoff of `2025-03-20T00:00:00Z` (UTC). The latest eligible revision time was `2025-03-19T23:59:59Z`.

The snapshot dates describe source selection. Individual revisions may be older. To inspect the source for a specific record, look up its `source_record_id` in `evidence_annotations.jsonl` and follow the revision links in `upstream`.

## Download and installation

All three archives are available on [Zenodo](https://zenodo.org/records/25254095). Replace all three archives together when upgrading. Rebuild the serialized corpus and retrieval indexes, then use fresh prediction and evaluation directories. Previous results refer to a different corpus and evidence set.

| Download | Local destination |
| --- | --- |
| [qa_pairs.jsonl.gz](https://zenodo.org/records/25254095/files/qa_pairs.jsonl.gz?download=1) | Decompress to `Data/qa_pairs.jsonl` |
| [evidence_annotations.jsonl.gz](https://zenodo.org/records/25254095/files/evidence_annotations.jsonl.gz?download=1) | Decompress to `Data/evidence_annotations.jsonl` |
| [data_repository.tar.gz](https://zenodo.org/records/25254095/files/data_repository.tar.gz?download=1) | Extract into `Data/` |

From the repository root, download and extract the files:

```bash
mkdir -p Data outputs/downloads/v1.1.1
curl --fail --location --output outputs/downloads/v1.1.1/qa_pairs.jsonl.gz 'https://zenodo.org/records/25254095/files/qa_pairs.jsonl.gz?download=1'
curl --fail --location --output outputs/downloads/v1.1.1/evidence_annotations.jsonl.gz \
  'https://zenodo.org/records/25254095/files/evidence_annotations.jsonl.gz?download=1'
curl --fail --location --output outputs/downloads/v1.1.1/data_repository.tar.gz \
  'https://zenodo.org/records/25254095/files/data_repository.tar.gz?download=1'
(cd outputs/downloads/v1.1.1 && sha256sum -c ../../../Data/releases/v1.1.1/SHA256SUMS)
gzip -dc outputs/downloads/v1.1.1/qa_pairs.jsonl.gz > Data/qa_pairs.jsonl
gzip -dc outputs/downloads/v1.1.1/evidence_annotations.jsonl.gz > Data/evidence_annotations.jsonl
tar -xzf outputs/downloads/v1.1.1/data_repository.tar.gz -C Data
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

## QA Pairs — `qa_pairs.jsonl`

There is one row per question:

| Field | Meaning |
| --- | --- |
| `question_id` | Unique string; IDs need not be consecutive |
| `question` | Final rewritten question |
| `answers` | Nonempty confirmed-answer array; each item has string `id` and `label` |
| `domain` | `movies` or `tvseries` |
| `source_split` | Original CompMix-IR split, one of `train`, `dev`, or `test` |
| `evidence_refs` | References to this question’s Golden Evidence $E_g(q)$ |

The `source_split` field records provenance only. We matched each `question_id`, including rewritten questions, to the original CompMix [train](https://qa.mpi-inf.mpg.de/compmix/train_set.json), [dev](https://qa.mpi-inf.mpg.de/compmix/dev_set.json), or [test](https://qa.mpi-inf.mpg.de/compmix/test_set.json) file used for the CompMix-IR split definitions. Of the 500 questions, 272 originate from train, 82 from dev, and 146 from test. Selecting dev and test yields 228 questions. These labels do not define training data for HERO-QA or guarantee that a model has never seen a question. Keep them out of model inputs.

Answer `id` is empty and confirmed answer text is stored in `label`. KG references are the `kg:sha256:…` record IDs themselves. Each identifies exactly one canonical statement, and references within a question are unique. Table and infobox references identify the selected table row, whole table, infobox key–value pair or image caption through their selectors.

Resolve each `evidence_refs` value through `gold_units[].ref` in the annotation file, then use that row's `repository_file` and `source_record_id` to locate content. Evidence content is not duplicated in QA. Methods use question text and domain as inputs and index corpus content only. Confirmed answers, QA references, annotation selectors, and collection labels must not enter retrieval documents or generation prompts.

## Data Corpus — `data_repository/`

| File | Type label | Record ID field | Stored source record |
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

Existing recovery metadata and entity bindings do not establish question-specific support. Upstream URLs alone do not reproduce byte-identical extraction, span/header handling, list/link parsing, type conversion, or recovery rules.

## Evidence Annotations — `evidence_annotations.jsonl`

There is one annotation row per source record in the Data Corpus:

| Field | Meaning |
| --- | --- |
| `source_record_id` | Corpus record ID |
| `source_type` | `kb`, `table`, or `info` |
| `repository_file` | Corpus path relative to `Data/` |
| `collection` | `golden_evidence`, `distractor_1`, `distractor_2`, or `distractor_3` |
| `upstream` | Source provenance, including all merged KG occurrences |
| `gold_units` | Verified evidence references and selectors across questions, empty for distractors |
| `gold_units[].ref` | Exact value used by QA `evidence_refs` |
| `gold_units[].selector` | Unit identity or position within the corpus record |

For a KG statement in $D_E$, `gold_units` contains one item. Its `ref` equals `source_record_id`, and its selector is `{"unit":"statement"}`. A question’s `evidence_refs` determine whether that statement belongs to its Golden Evidence.

Table/infobox selectors are positional and zero-based:

| Selected content | Selector |
| --- | --- |
| Complete KG statement | `{"unit":"statement"}` |
| Table data row | `{"unit":"table_row","row_index":2,"whole_table":false}` |
| Complete table | `{"unit":"whole_table","whole_table":true}` |
| Infobox key–value pair | `{"unit":"infobox_field","field":"Language","field_occurrence":0,"row_index":15}` |
| Infobox image-caption row | `{"unit":"infobox_row","row_index":0}` |

Table `row_index` addresses `rows`, excluding separately stored headers. Infobox `field_occurrence` counts repeated equal field names in original order; an optional field `row_index` must agree with its stored row identity. For `infobox_row`, the selected row has `row_type="image_caption"`.

A manually assigned table/infobox reference may not embed its parent ID; use the annotation's `source_record_id` instead of splitting the reference. A record’s `gold_units` list combines verified selections across questions. Follow the references for the current question to identify its support. The schema does not specify which selections are jointly necessary, interchangeable or sufficient on their own.

## Collections and assignment boundary

Each source record belongs to exactly one collection. The following counts come from the V1.1.1 release. The columns count records by **source type**. Each Wikidata record holds one statement, and Wikipedia records preserve whole structures.

| Collection label | Paper | Wikidata records | Table records | Infobox records | Total records |
| --- | --- | ---: | ---: | ---: | ---: |
| `golden_evidence` | $D_E$ | 761 | 580 | 406 | 1,747 |
| `distractor_1` | $D_1$ | 108 | 13 | 5 | 126 |
| `distractor_2` | $D_2$ | 11,368 | 5,431 | 5,652 | 22,451 |
| `distractor_3` | $D_3$ | 138,296 | 11,770 | 15,828 | 165,894 |
| **Data Corpus** | $D$ | **150,533** | **17,794** | **21,891** | **190,218** |

The [segment evaluator](../evaluation/README.md#quality-metrics) counts **803,140 data segments** in the shared corpus. These comprise 150,533 KG statements, 401,572 nonempty data rows in 17,794 tables and 251,035 nonblank key–value pairs in 21,803 infoboxes. The other 88 infobox records contain no eligible pair. Keep all 21,891 records for context and selector resolution.

For retrieval, use the serializer’s `unit_id` for each segment. A manual evidence reference may differ from this ID. Resolve a question’s references via the annotations first. A whole-table annotation contributes all eligible rows, and an image caption contributes no retrieval segment. Both selectors remain available for citations. See the [ranking format](../evaluation/README.md#inputs).

We deduplicate KG statements by canonical content. A statement verified for any question belongs to $D_E$, even if another occurrence was rejected. Unselected statements from the same upstream entity can still enter $D_1$. For remaining statements with multiple eligible occurrences, assignment follows the priority $D_1$, then $D_2$, then $D_3$.

Collection membership is global. A record absent from one question’s references may still support its answers. Automated screening can miss valid alternatives. To evaluate a subset of collections, filter annotations by `collection` and select corpus records by ID. Report which collections you used.

### Candidate construction

Candidate screening operates on complete source records. KG statements are then canonicalized and assigned using the global collection priorities above:

- **$D_1$** — Automatic annotation candidates that remain after screening for potential answer support. V1.1.1 removes the complete source when a reviewed statement, table row or infobox field provides support.
- **$D_2$** — BGE-M3 retrieves the top 100 chunks per rewritten question; complete source records are merged across 500 questions. GPT-6.1 Sol with Ultra reasoning screens the shared repository for direct, joint, or useful partial support and removes supporting source records globally.
- **$D_3$** — Exclude previously selected/supporting source records, then per question uniformly sample 500 chunks without replacement with cosine similarity strictly below 0.3 and seed `20261126`. Restore complete source records, merge duplicates, and apply the same screening and global removal.

Screening uses final questions and confirmed answers. Background repeated in a question is not removed on that basis alone.

## Evaluation and licensing

Serialization and embedding indexes must use the installed corpus and its record IDs. See [evaluation](../evaluation/README.md) for submission formats and metric definitions, and [data licensing](LICENSE.md) for licensing notices.
