# Naive RAG baseline

For HERO-QA, Naive RAG serializes source records from the Data Corpus and searches one BGE Large index in a single pass. A **chunk** is a span of serialized text used for retrieval. It can split a long data segment or cover several segments. The generator receives the full records selected by the top chunks and returns answers with citations.

A citation identifies the content the model uses to support an answer. The [Evidence Annotations](../../Data/README.md#how-to-read-the-annotations) identify human-verified support for evaluation and stay outside the index and generation prompt.

Method settings are in [configs/method.yml](configs/method.yml). Machine-specific paths, devices, and token budgets are in [configs/runtime.yml](../../configs/runtime.yml); paths in that file resolve relative to its directory. Run all commands below from the repository root.

## Install the environment

Install Conda and the system tools required for the local native backend. On Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates tar gzip unzip build-essential gcc-13 g++-13
conda env create -f baseline/naive_rag/environment.yml
conda activate Hero
python -m pip install --no-deps -e baseline/naive_rag
```

The supplied environment uses Python 3.11, PyTorch with CUDA 12.6, and GPU Faiss with CUDA 12.9. Consult the [reference environment](../../reproducibility/README.md) when selecting builds compatible with your GPU and NVIDIA driver. Adapt the environment specification before creating the environment if your platform requires different builds. The shell scripts use the `Hero` environment; set `HERO_CONDA_ENV` if you use another name.

## Prepare the data and models

Download and extract the dataset using the [data guide](../../Data/README.md#download-and-installation), then serialize the three corpus files:

```bash
bash scripts/prepare_data.sh --output-dir outputs/serialized/naive-rag-fixed-serialization-v3
```

This reads only `kg.jsonl`, `tables.jsonl`, and `infoboxes.jsonl` under `Data/data_repository/`, and writes `records.jsonl`, `labels.json`, and `summary.json`. Use a new output directory. `--workers` sets the number of serialization threads.

Index construction downloads `BAAI/bge-large-en-v1.5` at revision `d4aa6901d3a41ba39fb536a557fa166f842b0e09`. Prepare the local Qwen generator and tokenizer at the default runtime paths:

```bash
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf \
  --revision 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 --local-dir models
hf download Qwen/Qwen3.8-27B tokenizer.json tokenizer_config.json vocab.json merges.txt \
  generation_config.json chat_template.jinja \
  --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir models/qwen3.8-27b-tokenizer
```

## Build the local generator backend

The following builds the llama.cpp b13006 backend for the reference RTX A6000, whose compute capability is 8.6. It combines the release's shared core libraries with a CUDA 12.6 backend built from the same source tag. The separate build toolchain is specified in the repository's Conda lock file.

For another supported NVIDIA architecture, set `cuda_arch` accordingly and update the worker, backend, and toolchain paths in `configs/runtime.yml` to match the resulting directory. The configured context and input budgets also require sufficient GPU memory.

```bash
cuda_arch=86
llama_root="$PWD/outputs/llama-cpp/b13006"
toolchain="$llama_root/toolchain-cu126"
runtime="$llama_root/runtime-cu126-sm${cuda_arch}"
build="$llama_root/build-cu126-sm${cuda_arch}"
mkdir -p "$runtime/lib"
conda create --prefix "$toolchain" --file reproducibility/naive-rag-cuda126-toolchain-conda-linux-64.lock

git clone --depth 1 --branch b13006 https://github.com/ggml-org/llama.cpp.git "$llama_root/source"
archive="$llama_root/llama-b13006-bin-ubuntu-cuda-12.8-x64.tar.gz"
curl -fL --retry 2 \
  https://github.com/ggml-org/llama.cpp/releases/download/b13006/llama-b13006-bin-ubuntu-cuda-12.8-x64.tar.gz \
  -o "$archive"
tar -xzf "$archive" -C "$llama_root"

"$toolchain/bin/cmake" -S "$llama_root/source" -B "$build" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$toolchain/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_COMPILER="$toolchain/bin/nvcc" -DCUDAToolkit_ROOT="$toolchain" \
  -DCMAKE_CUDA_ARCHITECTURES="${cuda_arch}-real" -DBUILD_SHARED_LIBS=ON \
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CUDA=ON \
  -DGGML_CUDA_FA_QUANTS=q8_0-q8_0 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF
"$toolchain/bin/cmake" --build "$build" --target ggml-cuda --parallel 4
cp -a "$llama_root/llama-b13006/"lib*.so* "$runtime/lib/"
cp "$build/bin/libggml-cuda.so" "$runtime/lib/libggml-cuda.so"

/usr/bin/g++-13 -O2 -std=c++17 \
  -I"$llama_root/source/include" -I"$llama_root/source/ggml/include" \
  baseline/naive_rag/native/llama_q8_worker.cpp \
  -L"$runtime/lib" -Wl,-rpath,"$runtime/lib" -l:libllama.so.1 -l:libggml.so.1 \
  -o "$runtime/hero-naive-rag-worker"
```

## Build an index and run

Select one visible GPU. Build the index once, then run the K=100 preset:

```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/build_index.sh \
  --serialized-dir outputs/serialized/naive-rag-fixed-serialization-v3 \
  --output-dir outputs/indexes/bge_large
bash scripts/run_experiment.sh \
  --experiment configs/experiments/naive_rag_bge_large_k100.yml \
  --index-dir outputs/indexes/bge_large --seed 20261201 \
  --run-dir outputs/runs/naive-rag-k100
```

A full run processes all 500 questions, writes efficiency summaries, and evaluates quality, including AE-Match. The evaluator checks Answer Set EM first and sends only exact matches with citations to the local Qwen3.8-27B evidence judge. To defer the judge, add `--skip-judge` and later run:

```bash
bash scripts/evaluate.sh --run-dir outputs/runs/naive-rag-k100 \
  --ae-match --ae-match-config configs/runtime.yml
```

For a small inference trial, use a different run directory and add `--debug --limit 3`. The evaluator scores the submitted questions and summarizes their generation efficiency. `--config` selects another runtime file, `--mode thinking` selects the thinking profile, and `--resume` continues the same experiment. Each new experiment uses its own run directory. See the [evaluation guide](../../evaluation/README.md) for score definitions and output format.

## Serialization, chunking, and retrieval

- **Knowledge graphs (KGs)** — Each source is one complete statement with subject, relation, typed value, qualifiers, and rank. It uses the dataset's canonical statement ID and a `statement` citation selector.
- **Tables** — Serialization preserves page and section context, captions, layered headers, row/column coordinates, and cell contents.
- **Infoboxes** — Serialization preserves page and section context, ordered key–value pairs, repeated field names, internal headings, and captions.

BGE Large uses CLS pooling, float32 computation and vectors, L2 normalization, and its query instruction. Each chunk fits the native 512-token input limit, including context and special tokens, with approximately 10% overlap within a source. For retrieval, table cell and infobox field values retain their first 100 tokens. Full source text is retained for generation. Wide table rows are split into consecutive column groups with their own headers and coordinates; oversized units are split at native token boundaries.

Faiss `IndexFlatIP` searches one logical dense index combining all three source types. GPU segments are searched exhaustively and their results merged. Equal-score ordering follows the backend result order.

The experiment's **K is the number of chunks used to select generator evidence**, with supported values `5, 10, 20, 30, 40, 50, 60, 70, 80, 100`. Selected chunks restore their complete parent records, deduplicated in first-hit order, with no backfill. For scoring, `retrieved_segment_ids` concatenates the primary `coverage[].unit_id` entries of the top chunks in retrieval order. Within a chunk, segments follow their original source order. Text copied solely for overlap adds no units. Fragments of the same row keep one ID, and other rows restored for generation earn no retrieval credit.

The evaluator keeps the first occurrence of each eligible segment. A chunk can yield multiple segments, so the number of scored segments can exceed the chunk count. The order within a chunk can affect all four retrieval metrics. Set the shared cutoff for Precision, Recall, Hit and MRR with `--rank-k` on the run command or `--k` on `scripts/evaluate.sh` (default 50). Keep the index’s `chunk_map.jsonl` for reproducibility.

## Generator settings

The local generator uses Qwen3.8-27B UD-Q4_K_M, Q8_0 KV caches, and the model's pinned tokenizer and chat template. The worker is reused across questions and clears the previous context before each request. The default logical batch and micro-batch size is 10,240 tokens, with logits computed only at the final input position during prefill.

| Mode | Input budget | Reasoning budget | Final-answer budget | Context window |
| --- | ---: | ---: | ---: | ---: |
| Non-thinking (default) | 231424 | 0 | 2048 | 262144 |
| Thinking | 231424 | 28672 | 2048 | 262144 |

The input budget includes instructions, examples, question, evidence, and chat formatting. Budget overflow fails explicitly; the runner does not reduce K or remove evidence. Runtime overrides are in `configs/runtime.yml`. The current native worker uses the 262,144-token context window.

| Sampling setting | Non-thinking | Thinking |
| --- | ---: | ---: |
| `temperature` | 0.7 | 1.0 |
| `top_p` | 0.80 | 0.95 |
| `top_k` | 20 | 20 |
| `min_p` | 0.0 | 0.0 |
| `presence_penalty` | 1.5 | 0.0 |
| `repetition_penalty` | 1.0 | 1.0 |

These profiles follow the [pinned Qwen model documentation](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md). Thinking mode uses `reasoning_effort=xhigh`. Actual reasoning tokens count as output; reasoning text and token IDs are discarded.

Both backends use the same prompt assets under `prompts/`, with three fixed demonstrations outside the benchmark's 500 questions. Demonstrations are prompt content and are not added to the retrieval index. The current question can cite only its own visible evidence labels. The required response is:

```json
{"answers":["answer item"],"citations":["E1"]}
```

The runner maps labels to official source IDs and selectors. Generation uses final question text and retrieved corpus content; benchmark answers and annotations are reserved for evaluation.

### Optional API generator

Pass `--backend openai_api` and set the environment variable named by `generation.openai_api.api_key_env` (default `OPENAI_API_KEY`). The supplied configuration uses `gpt-6-luna` through OpenAI Responses with provider-default sampling, no tools, and `store=false`. Edit the model and endpoint in the method configuration for another compatible deployment. This replaces the local Qwen generator; BGE retrieval still uses the GPU index. [AE-Match](../../evaluation/ae_match/README.md) still requires the local Qwen3.8-27B judge. Use `--skip-judge` to defer it.

## Run outputs and recovery

| Output | Contents |
| --- | --- |
| `run_manifest.json` | Effective configuration, index metadata, prompt assets, and question order |
| `runtime.json` | Generator identity, embedding settings, and hardware |
| `logs/attempts.jsonl` | Durable request and question journal |
| `predictions.jsonl` | Answers, citations, status, and ranked `retrieved_segment_ids` |
| `trace.jsonl` | Visible source content and generation attempts with usage and timing |
| `efficiency.json` | Mean input tokens, output tokens, calls, and generation seconds per question |
| `metrics/` (K=50) or `metrics_kK/` (e.g. `metrics_k10/`) | Quality summary and per-question scores |

Each generation attempt has a 600-second deadline. The local adapter stops and closes the worker on timeout before retrying. Retryable transport failures, server errors, and timeouts allow three additional attempts, with a 5-second delay. Invalid final JSON, truncation, or invalid citations fail without repair calls.

For resume, rerun the original command with `--resume` and the same configuration, prompt assets, index, seed, and question order. Committed terminal questions, including failures, are skipped. Completed model generations remain in efficiency accounting even if subsequent answer parsing fails. The [evaluation guide](../../evaluation/README.md#efficiency) defines token, call, and timing accounting for the HERO-QA baselines.
