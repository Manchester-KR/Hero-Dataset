# BM25 + FiD baseline

This retriever + generator baseline adapts the BM25 + FiD comparison in [UniHGKR §6.4 and Table 6](https://aclanthology.org/2025.naacl-long.234.pdf#page=9) to the HERO-QA Data Corpus and evaluator. It uses the public CONVINSE ConvMix FiD checkpoint. The exact checkpoint and input length for the original comparison's BM25 row are unspecified; the settings below define this implementation.

## Install the environment and prepare inputs

Run all commands from the repository root. Install the shared Python environment using [the Naive RAG environment instructions](../naive_rag/README.md#install-the-environment), then install the additional BM25 packages:

```bash
python -m pip install --no-deps --target outputs/bm25/deps -r baseline/BM25/requirements.txt
export PYTHONPATH="$PWD/outputs/bm25/deps${PYTHONPATH:+:$PYTHONPATH}"
```

The [reference environment](../../reproducibility/README.md) lists hardware, driver, CUDA, and dependency versions. BM25 + FiD uses Transformers 5.20.2 and SentencePiece; it does not require the local Qwen worker unless you separately use the local Answer LLM judge.

Download and extract the [dataset](../../Data/README.md#download-and-installation). Create the shared serialization once:

```bash
bash scripts/prepare_data.sh --output-dir outputs/serialized/naive-rag-fixed-serialization-v3
```

Download the CONVINSE release archive and extract the FiD checkpoint. Prepare the pinned T5 tokenizer:

```bash
mkdir -p outputs/bm25/models/convinse-fid
curl -fL --retry 2 https://qa.mpi-inf.mpg.de/convinse/convmix_data/convinse.zip \
  -o outputs/bm25/models/convinse.zip
unzip -j outputs/bm25/models/convinse.zip \
  convinse/fid/best_dev/config.json convinse/fid/best_dev/pytorch_model.bin \
  -d outputs/bm25/models/convinse-fid
hf download google-t5/t5-base config.json spiece.model tokenizer.json \
  --revision a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 --local-dir models/t5-base-tokenizer
```

The default corpus path is `outputs/serialized/naive-rag-fixed-serialization-v3/records.jsonl`, and the default checkpoint path is `outputs/bm25/models/convinse-fid`. Override them with `--records` and `--checkpoint`. `--tokenizer` selects a local directory or Hugging Face tokenizer ID.

## Run and evaluate

```bash
export CUDA_VISIBLE_DEVICES=0
python baseline/BM25/run.py --k 100 --max-input-tokens 200 --encoder-batch-size 16 \
  --tokenizer models/t5-base-tokenizer --run-dir outputs/runs/bm25-fid-k100
bash scripts/evaluate.sh --run-dir outputs/runs/bm25-fid-k100
```

By default the run processes all 500 questions. Repeat `--question-id` to select a subset. Both quality and efficiency use the submitted question IDs. The evaluation command computes retrieval metrics and Answer Set EM. FiD generates answers without evidence citations, so the joint answer-and-cited-evidence metric is not reported for this baseline; leave Answer LLM disabled. See [evaluation](../../evaluation/README.md) for metric definitions.

Use `--question-id 9` for a one-question inference trial, a new `--run-dir` for another experiment, or `--device cpu` for CPU inference. `--retrieval-only` skips generation and writes empty answer/citation arrays; its efficiency means are `null`.

## Method settings

- **Retrieval.** `BM25Okapi` uses upstream defaults (`k1=1.5`, `b=0.75`, `epsilon=0.25`), lowercase literal-space tokenization, and descending scores, following the [UniHGKR BM25 script](https://github.com/ZhishanQ/UniHGKR/blob/f3df61db09633e2b01685ef7a505d9ddeadab77a/src_for_train/ST_code_bm25.py). The final single-turn question supplies the query. The renderer converts KG statements, table rows, and infobox key–value pairs into passages using the UniHGKR and CONVINSE conventions. It retains statement IDs and qualifiers and uses infobox headings as context. A retrieved passage is a candidate for support. Only human-verified support belongs to a question’s Golden Evidence.
- **K and deduplication.** `--k` limits raw passage hits, defaulting to 100. Within that prefix, identical `(title, text)` inputs retain their first ranked occurrence. FiD receives every surviving input without backfill. The prediction lists their `unit_id` values in `evidence_scores` order. Different rows of a table can earn separate hits. The evaluator filters ineligible units and retains the first occurrence of each segment. Precision and Recall use that full ranking. Hit and MRR use the cutoff passed to `scripts/evaluate.sh --k` (default 50).
- **Generation.** T5-base tokenizes each `question: … title: … context: …` input. The 200-token per-passage default follows the [CONVINSE inference wrapper](https://github.com/PhilippChr/CONVINSE/blob/98cfbb81ae1751cef589769c89efeaa818a8277c/convinse/heterogeneous_answering/fid_module/fid_module.py#L130) and its [FiD fork](https://github.com/PhilippChr/FiD/blob/7614a9be3270594b5d3edb0f3bf4450757a6935a/src/options.py#L39). Pass `--max-input-tokens 250` for the [original FiD paper's input length](https://aclanthology.org/2021.eacl-main.74.pdf#page=4). Each passage is encoded independently, and the decoder attends to all concatenated states. Generation is greedy with `max_length=50`, including the supplied decoder start token.
- **Answer selection.** A single answer is returned using CONVINSE's edit-distance selection over mentions and its default `yes` for detected existential questions. Candidate mentions come from selected source titles, links, dates, and typed KG data. If none are usable, the generated text is returned. The model does not read benchmark answers or evidence annotations.

## Outputs

| File | Contents |
| --- | --- |
| `settings.json` | Effective command arguments |
| `run_manifest.json` | Data location, method settings, question order, and run scope |
| `predictions.jsonl` | Ranked `retrieved_segment_ids`, answers, and empty citation lists |
| `details.jsonl` | Passage scores and counts, truncation counts, generated answer, usage, and timing |
| `trace.jsonl` | Per-question generation-attempt records for the shared evaluator |
| `efficiency.json` | Mean input tokens, output tokens, calls, and generation seconds per question |
| `metrics/` (K=50) or `metrics_kK/` (e.g. `metrics_k10/`) | Quality scores, created by the evaluation command |

Input tokens exclude padding. Output tokens exclude the supplied decoder start token and include any generated EOS. The shared accounting definitions are in [evaluation](../../evaluation/README.md#efficiency).
