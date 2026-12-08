# Hero Dataset

Hero Dataset is a question-answering benchmark over knowledge graphs, tables, and infoboxes.

The [baseline reproducibility guide](reproducibility/README.md) records the reference hardware, driver, CUDA builds, pinned dependencies, model artifacts, and K=100 run commands.

**v1.0.0 — official release, published 3 December 2026 on [Zenodo](https://zenodo.org/records/24781138), DOI [10.5281/zenodo.24781138](https://doi.org/10.5281/zenodo.24781138).** The dataset contains 500 human-confirmed questions, 665 answer items, and 2,291 confirmed golden evidence uses. Each KG record is one complete statement with all qualifiers and a content-derived ID.

Future compatible corrections use `1.0.x`, compatible additions use `1.x`, and breaking schema or benchmark changes require a new major version.

## Dataset downloads and layout

GitHub contains code, configuration, documentation, and licensing notices. Dataset JSONL files are hosted on Zenodo in three compressed downloads, excluded from Git:

| Download | Local destination |
| --- | --- |
| [qa_pairs.jsonl.gz](https://zenodo.org/records/24781138/files/qa_pairs.jsonl.gz?download=1) | Decompress to `Data/qa_pairs.jsonl` |
| [evidence_annotations.jsonl.gz](https://zenodo.org/records/24781138/files/evidence_annotations.jsonl.gz?download=1) | Decompress to `Data/evidence_annotations.jsonl` |
| [data_repository.tar.gz](https://zenodo.org/records/24781138/files/data_repository.tar.gz?download=1) | Extract into `Data/` |

Download all three v1.0.0 files together. Follow the [installation commands and checksums](Data/README.md#download-and-installation) to obtain this layout:

```text
Data/
├── qa_pairs.jsonl
├── evidence_annotations.jsonl
└── data_repository/
    ├── kg.jsonl
    ├── tables.jsonl
    └── infoboxes.jsonl
```

Install all five JSONL files together into the configured data root. See [data formats and installation](Data/README.md) for download instructions, checksums, schemas, and collection assignment rules.

Each KG line is one canonical statement: subject, relation, typed value, and the full qualifiers. Its `record_uid` is `kg:sha256:<64 lowercase hexadecimal characters>`. Equal canonical content is merged across source records, while all source occurrences remain available in provenance. QA uses this ID directly; the KG citation selector is `{"unit":"statement"}`. The repository contains 150,615 KG statements, 17,821 complete tables, and 21,920 complete infoboxes: 190,356 records in total. Tables and infoboxes use complete records and precise row/field selectors.

KG collection assignment occurs after content deduplication. Confirmed Golden Evidence takes priority, then distractors 1, 2, and 3 in order. Distractor 1 contains model-proposed candidates not selected as support during human review, including unselected statements within a source record that also contains confirmed Golden support. A fact selected as Golden anywhere still takes priority over every distractor origin. **Distractor evidence** is the union of distractors 1–3; the **evidence pool** combines Golden Evidence with those distractors. These provisional distractor categories correspond to paper categories N1, N2, and N3. Exact canonical KG content is disjoint across the four collections; this does not establish semantic inequivalence or exhaustive negative relevance.

## Naive RAG baseline

Naive RAG uses **BAAI/bge-large-en-v1.5** dense retrieval with a 512-token embedding limit and approximately 10% chunk overlap. Generation uses **Qwen3.8-27B UD-Q4_K_M** through llama.cpp with Q8_0 KV and a 2,048-token final-answer budget. Set paths and context/output budgets in `configs/runtime.yml`; see the [baseline instructions](baseline/naive_rag/README.md) for environment setup and hardware requirements.

For a fresh baseline installation, serialize the v1.0.0 data and build an index:

```bash
bash scripts/prepare_data.sh --output-dir outputs/serialized/naive-rag-fixed-serialization-v3
bash scripts/build_index.sh \
  --serialized-dir outputs/serialized/naive-rag-fixed-serialization-v3 \
  --output-dir outputs/indexes/bge_large_atomic_kg_v1_0
bash scripts/run_experiment.sh \
  --experiment configs/experiments/naive_rag_bge_large_k5.yml \
  --index-dir outputs/indexes/bge_large_atomic_kg_v1_0 \
  --run-dir outputs/runs/atomic_kg_v1_0
bash scripts/evaluate.sh --predictions /path/to/v1.0.0/predictions.jsonl --output-dir outputs/v1.0.0-run/metrics
```

Use matching data, serialization, and index paths for every command. Evaluation outputs and caches are bound to the dataset and evaluator configuration. Internal serialization identifiers such as `naive-rag-fixed-serialization-v3` describe the baseline protocol independently of the dataset release version. No baseline scores are supplied with this release.

## BM25 + FiD baseline

[BM25 + FiD](baseline/BM25/README.md) provides a sparse retrieval baseline adapted from the UniHGKR ConvMix comparison. It ranks linearized KG statements, table rows, and infobox entries with BM25Okapi. The configurable `--k` defaults to 100. After stable deduplication of the first K hits, FiD processes every retained evidence item and writes predictions for the shared evaluator.

## Evaluation

Evaluation reports Precision, Recall, Hit@50, MRR@50, Answer Set F1, Answer Set EM, and Answer LLM over all 500 questions using scorer `hero-quality-scorer-v13`. Precision and Recall use each question's complete returned source set, then are macro-averaged over questions; empty returns score zero. Only Hit@50 and MRR@50 apply a rank cutoff. KG retrieval is scored at statement level; table/infobox retrieval still uses their complete record IDs. F1/EM compare text sets after NFC, casefold, and whitespace normalization, preserving punctuation; there is no alias, ID, date, or unit matching. Gold annotations are not guaranteed exhaustive. Answer LLM uses a local Qwen or user-selected GPT/Claude API judge and awards credit only when both the complete answer is correct and the cited evidence supports it under the question's conditions. Compare scores with the same metric version and judge configuration; only caches matching the current judge context can be reused. Efficiency averages include completed model generations even when subsequent answer parsing or citation validation fails. See [evaluation](evaluation/README.md) for commands and definitions.

Repository software is licensed under [MIT](LICENSE). Contributed dataset material is licensed under CC BY 4.0, with upstream source licenses retained as described in [data licensing](Data/LICENSE.md). See [CITATION.cff](CITATION.cff) for citation of the published dataset.
