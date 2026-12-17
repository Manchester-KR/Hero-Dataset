# HEQA: A Benchmark for Evidence-grounded Question Answering over Heterogeneous Data

HEQA evaluates evidence retrieval and evidence-grounded question answering over Wikidata statements, Wikipedia tables, and infoboxes. It pairs 500 questions about movies and television series with 665 human-verified answers. For 403 questions (80.6%), the verified evidence spans at least two data types.

[Download HEQA v1.0.0 on Zenodo](https://zenodo.org/records/25287996) · [DOI 10.5281/zenodo.25287996](https://doi.org/10.5281/zenodo.25287996)

Download all three archives from Zenodo to get the complete dataset. This repository provides the [data guide](Data/README.md), [three baseline implementations](#run-a-baseline), [evaluation scripts](evaluation/README.md), and [baseline results](results/README.md).

| Paper term | Files under `Data/` | What they contain |
| --- | --- | --- |
| QA Pairs | `qa_pairs.jsonl` | Each question, its confirmed answer set and references to its Golden Evidence |
| Data Corpus | `data_repository/` | Shared source records from Wikidata and Wikipedia, including distractors |
| Evidence Annotations | `evidence_annotations.jsonl` | The mapping from evidence references to source records and selectors, with provenance and collection labels |

A **data segment** is a KG statement, a table row, or an infobox key–value pair. **Golden Evidence** consists of the segments verified as supporting a particular question’s answers. **Golden Evidence Data** contains the corresponding source records across questions. For example, a verified row supports an answer, while the corpus retains the entire table for context. The [data guide](Data/README.md#how-to-read-the-annotations) explains the release’s additional selectors and counts.

The shared corpus contains 803,140 data segments from Wikidata and English Wikipedia. The questions retain their original CompMix-IR splits (272 train, 82 development and 146 test).

## Download the dataset

Download all three archives and verify their [SHA-256 checksums](Data/SHA256SUMS). Follow the [installation instructions](Data/README.md#download-and-installation) to create this directory structure.

```text
Data/
├── qa_pairs.jsonl
├── evidence_annotations.jsonl
└── data_repository/
    ├── kg.jsonl
    ├── tables.jsonl
    └── infoboxes.jsonl
```

The [data guide](Data/README.md) describes each file, its ID fields and its role in the benchmark. The [data license](Data/LICENSE.md) documents source attribution.

To request the [English Wikipedia snapshot and historical Wikidata revisions](Data/README.md#source-snapshots) used to build the HEQA Base Corpus, please email Beiyu Xu at [beiyu.xu@postgrad.manchester.ac.uk](mailto:beiyu.xu@postgrad.manchester.ac.uk).

## Run a baseline

Each baseline combines a retriever and a generator. Compare all three on the 228 development and test questions. Run the commands from the repository root.

| Baseline | Retriever | Generator | Instructions |
| --- | --- | --- | --- |
| Naive RAG | BGE Large dense retrieval over text chunks | Qwen3.8-27B UD-Q4_K_M through llama.cpp | [Setup, model preparation, and execution](baseline/naive_rag/README.md) |
| BM25 + FiD | BM25 over KG statements, table rows, and infobox key–value pairs | CONVINSE ConvMix FiD | [Setup, checkpoint preparation, and execution](baseline/BM25/README.md) |
| UniHGKR-base + FiD | Domain-aware dense retrieval over KG statements, table rows, and infobox key–value pairs | CONVINSE ConvMix FiD | [Setup and dev/test prediction](baseline/UniHGKR/README.md) |

The [reference environment](reproducibility/README.md) lists the RTX A6000 48 GB hardware, NVIDIA driver, CUDA components, and dependency versions used in our experiments. Use it to select compatible dependencies for your own hardware.

The [baseline results](results/README.md) cover all three methods on the [228 dev/test questions](results/dev-test.csv) and two methods on [all 500 questions](results/full-set.csv).

## Evaluate predictions

Submit one prediction per question with a ranked list of **data segment IDs** in `retrieved_segment_ids`. The [evaluator](evaluation/README.md#quality-metrics) counts each eligible KG statement, table row or infobox key–value pair once at its first occurrence. Precision@K, Recall@K, Hit@K and MRR@K share the same cutoff on the first K distinct eligible segments (`--k`, default 50).

The evaluator averages over submitted IDs, including explicit failures. Compare methods on identical ID sets. Answer Set EM (Ans-EM) compares normalized answer sets. [Answer and Evidence Match (AE-Match)](evaluation/ae_match/README.md) requires both an exact set match and support for every answer from the system’s citations. Add `--ae-match` to run the evidence check with Qwen3.8-27B. Baseline runs report mean input tokens, output tokens, LLM calls and generation time in seconds per question.

Follow the [evaluation guide](evaluation/README.md) for prediction format, metric definitions, commands, and judge configuration. For predictions produced by another method:

```bash
bash scripts/evaluate.sh \
  --predictions path/to/predictions.jsonl \
  --output-dir outputs/my-method/metrics
```

## License and citation

Repository software is licensed under [MIT](LICENSE). Contributed dataset material is licensed under CC BY 4.0, with upstream licenses retained as described in [data licensing](Data/LICENSE.md). See [CITATION.cff](CITATION.cff) for the dataset citation.
