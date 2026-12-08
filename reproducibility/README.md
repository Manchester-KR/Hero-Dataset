# Reproducing the Hero Dataset baselines

This guide records the software and hardware used for the local Naive RAG and BM25 + FiD experiments on Hero Dataset v1.0.0. The package locks and driver inspection were captured on 8 December 2026 from the server used for the experiments. The archived Naive RAG runtime also records the GPU model, GPU memory, PyTorch build, CUDA version, model revisions, and generation settings. Install the three public dataset components using the [data instructions](../Data/README.md) and use the same dataset for retrieval and evaluation.

## Hardware and CUDA

| Component | Reference environment |
| --- | --- |
| GPU | One NVIDIA RTX A6000, 48 GB VRAM, 49,140 MiB reported by `nvidia-smi`, compute capability 8.6 (`sm_86`) |
| NVIDIA driver | Linux `535.309.01` |
| CUDA displayed by `nvidia-smi` | 12.2 |
| OS and CPU | Ubuntu 24.04 LTS on x86-64, kernel `6.8.0-147-generic`, glibc 2.39, AMD Ryzen Threadripper PRO 7965WX |
| Conda and Python | Conda 26.9.4 and Python 3.11.18 |
| PyTorch and cuDNN | `2.14.0+cu126`, compiled for CUDA 12.6, cuDNN 9.10.2 |
| Faiss GPU | 1.14.3, Conda CUDA 12.9 build, GPU `IndexFlatIP` |
| llama.cpp | `b13006` (`0379ee269bce6accf30c7f09a2eb81d1ecf21ddf`), published Linux x64 core libraries and a separately built CUDA 12.6 GPU backend |
| Native CUDA toolchain | NVIDIA CUDA 12.6.3, `nvcc` `12.6.85`, GCC/G++ 13.3.0 from Ubuntu, CMake 4.5.1, Ninja 1.13.2 |

The `nvidia-smi` banner describes the driver. PyTorch, Faiss, and the native worker use the separate CUDA builds listed above. The native GPU backend was compiled with `86-real` to emit device code for the reference GPU. Other GPUs require their own target architecture and compatible library and driver combinations. NVIDIA documents the limits of [CUDA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).

## Python environment

The [Conda lock](hero-runtime-conda-linux-64.lock) captures the installed Linux x86-64 package builds and archive hashes. The [pip lock](hero-runtime-pip-linux-64.txt) captures the PyTorch CUDA wheels and the full set of installed pip package versions. Key versions include NumPy 2.3.5, Transformers 5.20.2, Hugging Face Hub 2.4.0, Tokenizers 0.23.3, SentencePiece 0.2.3, PyYAML 6.0.3, HTTPX 0.28.1, and tqdm 4.70.1. BM25 + FiD also uses [rank-bm25 0.2.2 and RapidFuzz 3.14.3](../baseline/BM25/requirements.txt) in a separate project-local target.

Run from the repository root. Use the explicit locks on a compatible Linux x86-64 host. The lock includes the recorded x86-64-v4 package selection. For a different CPU or platform, resolve compatible builds from the [environment specification](../baseline/naive_rag/environment.yml) and record the resulting environment separately.

```bash
conda create -n Hero --file reproducibility/hero-runtime-conda-linux-64.lock
conda activate Hero
python -m pip install --no-deps -r reproducibility/hero-runtime-pip-linux-64.txt
python -m pip install --no-deps --no-build-isolation -e baseline/naive_rag
python -m pip check
python -m pip install --no-deps --target outputs/bm25/deps -r baseline/BM25/requirements.txt
export PYTHONPATH="$PWD/outputs/bm25/deps${PYTHONPATH:+:$PYTHONPATH}"
```

## Model artifacts

| Use | Artifact | Pinned revision or checksum |
| --- | --- | --- |
| Naive RAG retriever | `BAAI/bge-large-en-v1.5` model and tokenizer | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` |
| Naive RAG generator and local Answer LLM judge | `unsloth/Qwen3.8-27B-GGUF`, file `Qwen3.8-27B-UD-Q4_K_M.gguf` | Revision `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`. SHA-256 `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529` |
| Qwen tokenizer and generation metadata | `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| BM25 + FiD tokenizer | `google-t5/t5-base` | `a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1` |
| BM25 + FiD reader | CONVINSE ConvMix FiD checkpoint `convinse/fid/best_dev` | `pytorch_model.bin` SHA-256 `2eb0bab61cb202580f7051924fc122dce0c4f667a8975c5fe520c12464748f4a`. `config.json` SHA-256 `ca329cacca342681a305e4d9937227b38087f5081fa92618e03066e25695fa73` |

Naive RAG downloads the pinned BGE revision when building the index. Install Qwen at the locations used by [the runtime configuration](../configs/runtime.yml). Download the CONVINSE checkpoint as described in the [BM25 + FiD instructions](../baseline/BM25/README.md).

```bash
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf \
  --revision 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 --local-dir models
hf download Qwen/Qwen3.8-27B tokenizer.json tokenizer_config.json vocab.json merges.txt \
  generation_config.json chat_template.jinja \
  --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir models/qwen3.8-27b-tokenizer
hf download google-t5/t5-base config.json spiece.model tokenizer.json \
  --revision a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 --local-dir models/t5-base-tokenizer
```

## Naive RAG native runtime on the RTX A6000

The reference runtime uses the shared `libllama` and `libggml` libraries from the [llama.cpp b13006 Linux x64 CUDA 12 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13006). It loads a separately compiled `libggml-cuda.so` from the same source revision. The GPU backend links to the CUDA 12.6 runtime libraries in the [native toolchain lock](naive-rag-cuda126-toolchain-conda-linux-64.lock) and the host NVIDIA driver. Restore the toolchain, verify the source and release archive, and build the GPU backend and the repository's worker.

```bash
llama_root="$PWD/outputs/llama-cpp/b13006"
toolchain="$llama_root/toolchain-cu126"
runtime="$llama_root/runtime-cu126-sm86"
build="$llama_root/build-cu126-sm86"
mkdir -p "$runtime/lib"
conda create --prefix "$toolchain" --file reproducibility/naive-rag-cuda126-toolchain-conda-linux-64.lock

git clone --depth 1 --branch b13006 https://github.com/ggml-org/llama.cpp.git "$llama_root/source"
test "$(git -C "$llama_root/source" rev-parse HEAD)" = 0379ee269bce6accf30c7f09a2eb81d1ecf21ddf
archive="$llama_root/llama-b13006-bin-ubuntu-cuda-12.8-x64.tar.gz"
curl -fL --retry 2 \
  https://github.com/ggml-org/llama.cpp/releases/download/b13006/llama-b13006-bin-ubuntu-cuda-12.8-x64.tar.gz \
  -o "$archive"
printf '%s  %s\n' 04281426d6afe688409dfcc294e24751a457627f246d79004165590948ca0764 "$archive" | sha256sum -c -
tar -xzf "$archive" -C "$llama_root"

"$toolchain/bin/cmake" -S "$llama_root/source" -B "$build" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$toolchain/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_COMPILER="$toolchain/bin/nvcc" -DCUDAToolkit_ROOT="$toolchain" \
  -DCMAKE_CUDA_ARCHITECTURES=86-real -DBUILD_SHARED_LIBS=ON \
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

## K=100 reference settings

Naive RAG generation used repository commit `63d642c644226ae5a96e451f35018c6f07d8d2bb`. BM25 + FiD uses the baseline published in `475b516d95665e0e6d22c2861fd6bf4429bfb3e9`. The original archived summaries were scored with the evaluation code in `475b516d95665e0e6d22c2861fd6bf4429bfb3e9` using the historical scorer `hero-quality-scorer-v12` and the local `hero-answer-evidence-v5-en` judge. The current protocol uses `hero-quality-scorer-v13`: Precision and Recall use each question's complete returned source set before macro-averaging, and the rank metrics are Hit@50 and MRR@50. Recompute quality summaries from the saved predictions into fresh metric and cache paths with the current evaluator; do not report the archived summaries as current-protocol results.

- **Naive RAG.** BGE Large with 512-token inputs, 10% overlap, normalized float32 embeddings, and exact FAISS inner-product retrieval. Restore and deduplicate full parent records from the first 100 chunks. Use a 262,144-token context, a 231,424-token input budget, the non-thinking 2,048-token output budget, Q8_0 K/V, and the 10,240-token llama.cpp micro-batch. The run seed is `20261201`. Sampling settings are pinned in [the method configuration](../baseline/naive_rag/configs/method.yml).
- **BM25 + FiD.** BM25Okapi over evidence units. Select the highest-scoring 100 and deduplicate in rank order. Use every remaining input with a 200-token per-evidence cap, encoder batches of 16, and greedy generation with `max_length=50`. The archived profiling run used seed `20261201`. Its timing included input formatting and tokenization. The current reader records model computation plus output detokenization under the shared local timing protocol.

```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/prepare_data.sh --output-dir outputs/serialized/naive-rag-fixed-serialization-v3
bash scripts/build_index.sh \
  --serialized-dir outputs/serialized/naive-rag-fixed-serialization-v3 \
  --output-dir outputs/indexes/bge_large_atomic_kg_v1_0
bash scripts/run_experiment.sh --experiment configs/experiments/naive_rag_bge_large_k100.yml \
  --index-dir outputs/indexes/bge_large_atomic_kg_v1_0 --seed 20261201 \
  --run-dir outputs/reproduction/naive-rag-k100 --skip-judge
bash scripts/evaluate.sh --run-dir outputs/reproduction/naive-rag-k100 \
  --answer-llm --answer-llm-config configs/runtime.yml

python baseline/BM25/run.py --k 100 --max-input-tokens 200 --encoder-batch-size 16 \
  --tokenizer models/t5-base-tokenizer --run-dir outputs/reproduction/bm25-fid-k100
bash scripts/evaluate.sh --predictions outputs/reproduction/bm25-fid-k100/predictions.jsonl \
  --output-dir outputs/reproduction/bm25-fid-k100/metrics \
  --answer-llm --answer-llm-config configs/runtime.yml
```

Token counts use each model's tokenizer. Efficiency includes completed model generations even when later answer parsing or citation validation fails; the reference Naive RAG and BM25 + FiD runs each use 500 questions. Generation-time comparisons exclude retrieval and judging. Hardware and concurrent GPU load can affect timing.
