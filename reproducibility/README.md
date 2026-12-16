# Reference hardware and dependencies

This reference describes the environment used for the HERO-QA baselines. Use it to select compatible components for your hardware. Installation, model downloads, and native-worker builds are documented in the [Naive RAG instructions](../baseline/naive_rag/README.md); the [BM25 + FiD instructions](../baseline/BM25/README.md) cover its additional requirements. [UniHGKR-base + FiD](../baseline/UniHGKR/README.md) shares the FiD setup. The Conda environment name remains `Hero`.

## Hardware and CUDA

| Component | Reference environment |
| --- | --- |
| GPU | One NVIDIA RTX A6000, 48 GB VRAM, compute capability 8.6 (`sm_86`) |
| CPU | AMD Ryzen Threadripper PRO 7965WX, x86-64 |
| Operating system | Ubuntu 24.04 LTS, glibc 2.39 |
| NVIDIA driver | Linux `535.309.01` |
| CUDA displayed by `nvidia-smi` | 12.2 |
| PyTorch | `2.14.0+cu126`, built for CUDA 12.6 |
| cuDNN | 9.10.2.21 |
| Faiss GPU | 1.14.3, Conda CUDA 12.9 build |
| llama.cpp | `b13006`, Linux x64 core libraries with a CUDA 12.6 GPU backend |
| Native build tools | CUDA Toolkit 12.6.3, `nvcc` 12.6.85, GCC/G++ 13.3.0, CMake 4.5.1, Ninja 1.13.2 |

The CUDA version displayed by `nvidia-smi` describes the driver, not the CUDA build used by every package. PyTorch, Faiss, and the native worker use the separate versions above. The native backend targets `86-real` for the RTX A6000; another GPU requires its corresponding architecture and compatible driver/runtime libraries. The baseline expects one visible CUDA GPU. Consult NVIDIA's [CUDA minor-version compatibility guidance](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) when choosing a driver.

The [AE-Match evidence check](../evaluation/ae_match/README.md) ran separately on an NVIDIA GeForce RTX 5090 using Qwen3.8-27B UD-Q4_K_M. The generation costs in the [baseline results](../results/README.md) exclude this step.

## Python dependencies

| Component | Reference version |
| --- | --- |
| Conda / Python | 26.9.4 / 3.11.18 |
| NumPy | 2.3.5 |
| Transformers | 5.20.2 |
| Hugging Face Hub / Tokenizers | 2.4.0 / 0.23.3 |
| SentencePiece | 0.2.3 |
| PyYAML / HTTPX | 6.0.3 / 0.28.1 |
| tqdm | 4.70.1 |
| BM25 + FiD: rank-bm25 / RapidFuzz | 0.2.2 / 3.14.3 |

The [environment specification](../baseline/naive_rag/environment.yml) lists the baseline's direct dependencies. The [BM25 requirements](../baseline/BM25/requirements.txt) list its additional packages. Model identities and generation settings are documented with each method; metric definitions are in [evaluation](../evaluation/README.md).

## Lock files and portability

- [Runtime Conda lock](hero-runtime-conda-linux-64.lock): exact Linux x86-64 package builds for the reference Python, GPU Faiss, and their native dependencies.
- [Runtime pip lock](hero-runtime-pip-linux-64.txt): Python package versions, including the CUDA 12.6 PyTorch wheel and its CUDA libraries; intended to accompany the runtime Conda lock.
- [Native toolchain lock](naive-rag-cuda126-toolchain-conda-linux-64.lock): CUDA 12.6 build tools and libraries for the llama.cpp backend.

These locks describe the reference environment, not every supported machine. In particular, the runtime Conda lock includes an `x86-64-v4` CPU selection. For a different CPU, operating system, GPU architecture, or CUDA build, select compatible packages from the environment specification and keep the resulting versions with your experiment configuration.
