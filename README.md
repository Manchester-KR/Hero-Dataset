# Hero Dataset

Hero Dataset is a question-answering benchmark over knowledge graphs, tables, and infoboxes. The v1.1.0 release contains 500 human-confirmed questions, 665 answer items, and 2,291 golden evidence uses over 190,356 source records.

[Hero Dataset v1.1.0 on Zenodo](https://zenodo.org/records/25135970) (DOI [10.5281/zenodo.25135970](https://doi.org/10.5281/zenodo.25135970)) adds `source_split` to each question, recording its original CompMix-IR split (272 train, 82 dev, 146 test). The benchmark remains a single evaluation set. Existing v1.0.0 users only need to replace `qa_pairs.jsonl`. The annotations and corpus are unchanged from [v1.0.0 on Zenodo](https://doi.org/10.5281/zenodo.24781138).

## Download the dataset

Follow the [download and extraction instructions](Data/README.md#download-and-installation) to obtain:

```text
Data/
├── qa_pairs.jsonl
├── evidence_annotations.jsonl
└── data_repository/
    ├── kg.jsonl
    ├── tables.jsonl
    └── infoboxes.jsonl
```

The [data guide](Data/README.md) describes the fields, source IDs, evidence selectors, and collection labels. Each KG source is one complete qualified statement; table and infobox sources are complete records.

## Run a baseline

Each baseline combines a retriever and a generator. UniHGKR-base + FiD runs on the 228 original CompMix-IR dev and test questions in Hero v1.1.0. Run all commands from the repository root.

| Baseline | Retriever | Generator | Instructions |
| --- | --- | --- | --- |
| Naive RAG | BGE Large dense retrieval over text chunks | Qwen3.8-27B UD-Q4_K_M through llama.cpp | [Setup, model preparation, and execution](baseline/naive_rag/README.md) |
| BM25 + FiD | BM25 over KG statements, table rows, and infobox entries | CONVINSE ConvMix FiD | [Setup, checkpoint preparation, and execution](baseline/BM25/README.md) |
| UniHGKR-base + FiD | Domain-aware dense retrieval over KG statements, table rows, and infobox entries | CONVINSE ConvMix FiD | [Setup and dev/test prediction](baseline/UniHGKR/README.md) |

The [reference environment](reproducibility/README.md) lists the RTX A6000 48 GB hardware, NVIDIA driver, CUDA components, and dependency versions used in our experiments. Use it to select compatible dependencies for your own hardware.

## Evaluate predictions

Submit one prediction per question to evaluate. The evaluator averages over the submitted IDs, including explicit failures. Compare methods on identical ID sets. It reports macro Precision and Recall over each question's complete returned source set, Hit@K and MRR@K (`--k`, default 50), Answer Set EM, and optional Answer LLM. Ranked submissions have no fixed length limit. Baseline runs report mean input tokens, output tokens, LLM calls, and generation time in seconds per question.

Follow the [evaluation guide](evaluation/README.md) for prediction format, metric definitions, commands, and judge configuration. For predictions produced by another method:

```bash
bash scripts/evaluate.sh \
  --predictions path/to/predictions.jsonl \
  --output-dir outputs/my-method/metrics
```

## License and citation

Repository software is licensed under [MIT](LICENSE). Contributed dataset material is licensed under CC BY 4.0, with upstream licenses retained as described in [data licensing](Data/LICENSE.md). See [CITATION.cff](CITATION.cff) for the dataset citation.
