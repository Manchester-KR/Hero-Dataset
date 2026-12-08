# BM25 + FiD

This baseline adapts the BM25 + FiD comparison in [UniHGKR §6.4 and Table 6](https://aclanthology.org/2025.naacl-long.234.pdf#page=9) to Hero's released corpus and evaluator. It uses the public CONVINSE ConvMix reader checkpoint. The exact FiD checkpoint and input length used for the BM25 row in Table 6 are unspecified.

- **Retrieval.** `BM25Okapi` with its upstream defaults (`k1=1.5`, `b=0.75`, `epsilon=0.25`), lowercase literal-space tokenization, and descending scores follow the [UniHGKR BM25 script](https://github.com/ZhishanQ/UniHGKR/blob/f3df61db09633e2b01685ef7a505d9ddeadab77a/src_for_train/ST_code_bm25.py). The Hero single-turn question is already rewritten and supplies the query. Each evidence is a KG statement, a table row, or an infobox entry. Evidence text follows the linearization described in UniHGKR §3.1 and the public CONVINSE row parsers. The adapter preserves Hero's canonical statement IDs and statement qualifiers.
- **K and deduplication.** `--k` sets the number of raw evidence hits, with a default of 100. Within that prefix, identical `(title, text)` inputs keep their first ranked occurrence. Distinct rows from the same table remain separate reader inputs. Every surviving input goes to FiD with no second passage cap or backfill. Hero's retrieval results retain the first occurrence of each parent record and use the evaluator's limit of 100 output IDs. Precision and Recall use this complete returned source set; Hit@50 and MRR@50 use only its first 50 ranks.
- **Reader.** T5-base tokenizes each `question: … title: … context: …` sequence. The default `--max-input-tokens 200` follows the [CONVINSE inference wrapper](https://github.com/PhilippChr/CONVINSE/blob/98cfbb81ae1751cef589769c89efeaa818a8277c/convinse/heterogeneous_answering/fid_module/fid_module.py#L130) and its [FiD fork](https://github.com/PhilippChr/FiD/blob/7614a9be3270594b5d3edb0f3bf4450757a6935a/src/options.py#L39). For the [original FiD paper's length](https://aclanthology.org/2021.eacl-main.74.pdf#page=4), pass `--max-input-tokens 250`. The encoder processes each passage independently and the decoder attends to all concatenated states. Inference is greedy with the fork's `max_length=50`, including the decoder start token.
- **Answers.** A single answer is returned. The adapter follows CONVINSE's edit-distance selection over mentions and its default `yes` for detected existential questions. For Hero it derives mentions from the selected rows' titles, links, dates, and typed KG data. The generated string is used if the selected evidence has no usable candidate mentions. The model does not read benchmark answer labels or evidence annotations. Native outputs contain no citations.

## Setup

The [reproducibility guide](../../reproducibility/README.md) records the exact RTX A6000 environment, shared dependency locks, and pinned tokenizer revision used for the K=100 run.

Run commands from the Hero repository root. Use the Hero environment with Python 3.11, PyTorch and SentencePiece. The reader uses the T5 implementation in Transformers 5.20.2. Install the extra packages into a project-local target.

```bash
python -m pip install --no-deps --target outputs/bm25/deps -r baseline/BM25/requirements.txt
export PYTHONPATH="$PWD/outputs/bm25/deps${PYTHONPATH:+:$PYTHONPATH}"
```

The default corpus path is `outputs/serialized/naive-rag-fixed-serialization-v3/records.jsonl`. If missing, create it with the shared serializer.

```bash
bash scripts/prepare_data.sh --output-dir outputs/serialized/naive-rag-fixed-serialization-v3
```

The default reader path is `outputs/bm25/models/convinse-fid`. To reproduce it, download the [CONVINSE release archive](https://qa.mpi-inf.mpg.de/convinse/convmix_data/convinse.zip), then extract only the reader files. The tokenizer is loaded from `t5-base`. Set `HF_HOME` to use an existing Hugging Face cache, or pass `--tokenizer` with a local copy.

```bash
mkdir -p outputs/bm25/models/convinse-fid
curl -fL --retry 2 https://qa.mpi-inf.mpg.de/convinse/convmix_data/convinse.zip \
  -o outputs/bm25/models/convinse.zip
unzip -j outputs/bm25/models/convinse.zip \
  convinse/fid/best_dev/config.json convinse/fid/best_dev/pytorch_model.bin \
  -d outputs/bm25/models/convinse-fid
```

Published checkpoint SHA-256 as downloaded is `2eb0bab61cb202580f7051924fc122dce0c4f667a8975c5fe520c12464748f4a`.

## Run and evaluate

The default command below evaluates retrieval and strict answer-set metrics. Add `--answer-llm` to evaluate complete answers jointly with cited support using the current Hero judge. This FiD baseline emits an empty citation list. The joint judge receives no cited evidence for these predictions. Use fresh metric and cache paths when re-evaluating archived answer-only results.

```bash
python baseline/BM25/run.py --k 5 --run-dir outputs/bm25/k5
python baseline/BM25/run.py --k 100 --run-dir outputs/bm25/k100
bash scripts/evaluate.sh --predictions outputs/bm25/k100/predictions.jsonl \
  --output-dir outputs/bm25/k100/metrics
```

For a single-question check, add `--question-id 9`. `--device cpu` runs inference without a GPU. `--retrieval-only` runs the same retrieval path and produces no answer predictions. Every run directory contains `settings.json`, `predictions.jsonl`, and `details.jsonl`. The details include the pre-deduplication count, actual FiD evidence count, and number of truncated inputs.

`details.jsonl` records `generation_seconds` as the sum of `model_compute_seconds` (FiD encoding and decoder generation) and `detokenization_seconds` (output token IDs to text). The timer starts after retrieval, prompt construction, tokenization, and input placement on the device. Answer selection and output writing follow the timed stages. CUDA synchronization brackets model computation.
