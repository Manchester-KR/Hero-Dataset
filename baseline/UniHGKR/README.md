# UniHGKR-base + FiD

This HERO-QA V1.1.1 adaptation uses [UniHGKR-base](https://github.com/ZhishanQ/UniHGKR#32-evaluate-unihgkr-base-on-compmix-ir) and the top 100 retrieved passages described in [section 6.4](https://aclanthology.org/2025.naacl-long.234.pdf#page=9). It selects the 82 dev and 146 test questions by original CompMix-IR `source_split`. The model sees question text and a domain instruction during retrieval. Split labels, reference answers, and Golden Evidence annotations stay outside the model inputs.

## Setup and prediction

From the project root follow the [BM25 + FiD setup](../BM25/README.md#install-the-environment-and-prepare-inputs) through checkpoint and tokenizer preparation. Use the Hero environment, HERO-QA V1.1.1 QA Pairs file, shared serialized corpus and a CUDA GPU. The first retrieval downloads the pinned [retriever](https://huggingface.co/ZhishanQ/UniHGKR-base/tree/cc3c74026b0434e6d34641e9b71a2fc30019c75f). Choose a fresh run directory for each run.

```bash
export PYTHONPATH="$PWD/outputs/bm25/deps${PYTHONPATH:+:$PYTHONPATH}"
run_dir=outputs/unihgkr/dev-test-k100
python -m baseline.UniHGKR.retrieve \
  --records outputs/serialized/naive-rag-fixed-serialization-v3/records.jsonl \
  --run-dir "$run_dir"
python -m baseline.UniHGKR.predict --run-dir "$run_dir" \
  --tokenizer models/t5-base-tokenizer
```

Pass the actual records path to `--records` when reusing an existing serialization. Keep the same corpus and QA files for both steps. Prediction checks their SHA-256 hashes.

## Method and outputs

- The shared evidence renderer converts KG statements, table rows, and infobox key–value pairs into passages. The all-source retriever uses normalized 768-dimensional CLS vectors, a 512-token encoder limit, query batches of 32 and corpus batches of 256. It ranks by exact dot product with corpus order as the tie breaker.
- All 100 ranked passages enter the shared CONVINSE ConvMix FiD reader. Each formatted question, title and passage has a combined limit of 200 T5 tokens. Encoder batches contain up to 16 passages. Greedy decoding uses a maximum length of 50 including the start token.
- `retrieval.jsonl` keeps the passage ranking and scores. `predictions.jsonl` stores the answer selected by the shared CONVINSE answer adapter, an empty citations list and `retrieved_segment_ids` in the order of `hits[].evidence.unit_id`. The evaluator keeps the first occurrence of each eligible segment without backfill. Rows or fields in the same source retain separate ranks. FiD returns no evidence citations, so Answer LLM is omitted. `details.jsonl` retains raw FiD answers and selection details. `trace.jsonl` records per-question generation usage and timings.
- `settings.json` and `run_manifest.json` describe the inputs and configuration. Run `bash scripts/evaluate.sh --run-dir "$run_dir"` from the repository root to score all 228 predictions and summarize generation efficiency. See the [evaluation guide](../../evaluation/README.md) for details.
