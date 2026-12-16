# HERO-QA v1.0.0 baseline results

## Paper results on 228 questions

[Download the dev/test results (CSV)](dev-test.csv). All three methods use the same 82 development and 146 test questions. Scores are macro-averaged percentages.

| Method | Precision@50 | Recall@50 | Hit@50 | MRR@50 | Answer Set EM | Answer LLM |
|---|---:|---:|---:|---:|---:|---:|
| Naive RAG | 5.79 | 62.67 | 94.30 | 54.64 | 77.19 | 92.44 |
| BM25 + FiD | 2.65 | 36.65 | 64.91 | 32.74 | 29.82 | — |
| UniHGKR-base + FiD | 8.24 | 82.64 | 99.56 | 89.37 | 40.79 | — |

## Supplementary results on 500 questions

[Download the full evaluation matrix (CSV)](full-set.csv)

These supplementary results cover all 500 questions, including the 272 questions from the CompMix-IR training split. The paper compares three systems on the 228 development and test questions. UniHGKR-base was trained on CompMix-IR training questions, so it is excluded from the full-set comparison.

| Method | Precision@50 | Recall@50 | Hit@50 | MRR@50 | Answer Set EM | Answer LLM |
|---|---:|---:|---:|---:|---:|---:|
| Naive RAG | 5.21 | 62.67 | 94.80 | 46.81 | 78.20 | 92.39 |
| BM25 + FiD | 2.38 | 33.74 | 60.40 | 28.27 | 28.20 | — |

Scores are macro-averaged percentages. Retrieval and Answer Set EM include all 500 questions. The two failed Naive RAG predictions receive zero on the answer metrics. For Answer LLM, we checked the original Qwen3.8-27B judge inputs against the filtered citations. Fourteen predictions lost citations and have no updated judgment. The remaining 486 questions include 449 passes (92.39%). FiD does not return citations.

## Scoring protocol

We scored archived top-100 runs against [HERO-QA v1.0.0](https://zenodo.org/records/25287996). We excluded records outside the released corpus from rankings and citations, preserved the order of the remaining results and kept the original answers. We did not refill the rankings or rerun generation.

Both tables and the [public evaluator](../evaluation/README.md#quality-metrics) use the paper’s **data segment** protocol. Follow the [dev/test instructions](../evaluation/README.md#evaluate-the-papers-228-question-subset) to select the paper’s question IDs. For each question, we expand whole-table annotations into nonempty rows, exclude image captions and keep only KG statements, nonempty table rows and normal infobox fields with nonblank keys and values. For all four retrieval metrics, we keep the first occurrence of each eligible segment and score the first 50 distinct segments. Precision@50 divides the number of relevant segments in this prefix by 50. Recall@50 divides it by the total number of relevant segments for that question.

BM25 uses the ranked evidence after reader-input deduplication. UniHGKR uses the segment IDs in retrieval order. Naive RAG uses ranked chunks and the original source order within each chunk. We reconstructed primary chunk coverage from the original retrieval corpus with the BGE-large tokenizer, a 512-token budget, a 100-token cell limit and 10% overlap. The original chunk map was unavailable for direct comparison.

## Generation cost per question

| Method | Input tokens | Output tokens | Calls | Generation time (s) |
|---|---:|---:|---:|---:|
| Naive RAG | 75,887.70 | 25.24 | 1.00 | 75.93 |
| BM25 + FiD | 6,126.30 | 4.31 | 1.00 | 0.33 |

These means come from the original NVIDIA RTX A6000 (48 GB) runs. All 500 questions had a completed generation attempt. Costs exclude retrieval and judging. Token counts use each generator’s tokenizer.
