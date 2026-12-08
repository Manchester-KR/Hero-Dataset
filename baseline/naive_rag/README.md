# Naive RAG baseline

The Hero Dataset Naive RAG baseline uses fixed serialization of KG, table, and infobox sources; native-tokenizer chunking; BGE Large dense embeddings; one unified dense index; one retrieval pass; and LLM answers with citations. There is no reranker.

The implementation includes serialization, GPU embedding and Faiss, full-source restoration, local llama.cpp and OpenAI Responses generation, failure recording, resume, and evaluation. The local baseline uses pinned BGE Large embeddings, the Qwen UD-Q4_K_M GGUF checkpoint, and Q8_0 KV.

Method rules are in `configs/method.yml` relative to this directory. Runtime paths and token budgets are in the repository's `configs/runtime.yml`; relative paths resolve from that configuration file's directory.

The Python distribution is `hero-naive-rag`; the command module is `naive_rag`. Existing serialized data, indexes, runs, and caches retain their original bound tags and configurations. Rebuild serialized data and indexes and start fresh runs and caches for the current names, or use the frozen commit recorded with a historical run; do not rewrite archived manifests or cache contexts.

## Environment and serialization

Use Conda `Hero` with Python 3.11. The [reproducibility guide](../../reproducibility/README.md) pins every recorded package and documents the A6000 driver, CUDA components, and native worker build. The compact `environment.yml` specifies the main dependencies. The API adapter uses HTTPX directly.

```bash
conda env create -f baseline/naive_rag/environment.yml
conda activate Hero
python -m pip install -e baseline/naive_rag
```

The reference llama.cpp CUDA backend was compiled for the RTX A6000 at SM 8.6. Use the build instructions in the reproducibility guide for that GPU. Run a small debug job on the target GPU to check the loaded backend and the input budget before timing a full experiment.

Install [Hero Dataset v1.0.0](https://zenodo.org/records/24781138), the initial release published on 3 December 2026, using the [data instructions](../../Data/README.md). The dataset JSONL files are distributed through Zenodo. Run from the repository root:

```bash
bash scripts/prepare_data.sh --output-dir outputs/serialized/naive-rag-fixed-serialization-v3
```

`--workers` controls serialization threads (default 4); it does not authorize concurrent access to a shared GPU Faiss object. The output directory must not exist. Only these corpus files are read:

- `Data/data_repository/kg.jsonl`
- `Data/data_repository/tables.jsonl`
- `Data/data_repository/infoboxes.jsonl`

Outputs are `records.jsonl` (one complete source with `context_text`, `units`, and original coordinates), `labels.json` (names available in the corpus), and `summary.json` (serialization counts/status). These are neither chunks nor embeddings.

## Fixed serialization

- **KG:** each source is exactly one complete canonical statement with Subject, Relation, Value, Qualifiers, and available Rank. Entity/property IDs, qualifier associations, date precision, quantity units, and provenance are retained. There are no multi-target KG sources. Raw statement qualifiers determine their values; normalized copies supply names only. The source ID is its `kg:sha256:…` content identity, and its single citable unit uses `{"unit":"statement"}`.
- **Tables:** Markdown rows retain page, section, caption, layered headers, original row/column coordinates, list boundaries, and cell content.
- **Infoboxes:** retain page and section, then fields/values in original order, including repeated fields, internal headings, and image captions. Headings do not become invented citable fields. Caption rows use `infobox_row` selectors addressed by their position in the source `rows` array.

Table/infobox IDs include `@occ` suffixes where present and identify records with row/field selectors. KG IDs identify complete statements. Serialization units are not embedding chunks. The canonical hash excludes labels, source IDs, rank, revision, and references; full merged occurrence provenance is retained in annotations and is not itself a retrieval label.

## Chunking and embedding

BGE Large runs on GPU with a fixed model/tokenizer revision and one index combining all three formats:

| Model | Revision | Dimensions / maximum input |
| --- | --- | --- |
| `BAAI/bge-large-en-v1.5` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` | dense-only 1024 / 512 tokens |

Official model modules provide CLS pooling. Computation and stored vectors use float32, with L2-normalized query/document vectors. Queries use the model’s short-query retrieval instruction. Passages are encoded directly. Batch size initially defaults to 1 and may be explicitly adjusted after hardware trials.

BGE Large's native tokenizer counts the entire chunk, including overlap, repeated context, headers, coordinates, and special tokens. Adjacent chunks reuse the preceding body’s suffix with a target of 51 tokens (10% of 512, rounded). The overlap can be shorter at a tokenization boundary or when the preceding body is shorter. Overlap stays within a parent record and is recorded in the chunk map.

For retrieval only, each rendered table data-cell value and infobox field value keeps its first **100 tokens**, excluding special tokens. The tail is discarded, not emitted as another fragment. Field names, column names, entity titles, and internal headings are retained. KG statements are not subject to this cell-value cap. Full source serialization and `Data/` are unchanged; chunk coverage records truncation and original coordinates. Changing this rule requires rebuilding the index.

- **Table rows:** pack original rows with all columns when possible. If one row exceeds the budget, greedily group consecutive columns from left to right. If columns 1–5 fit but column 6 does not, column 6 starts the next block. Each block repeats its own column headers, page context, and source row index, retaining original column indexes. No additional identity column is selected or repeated.
- **Infobox fields:** pack field rows, repeating the entity title and active internal section heading. Preserve field names, original order, and repeated-name occurrence. Internal headings provide context without changing field identity.
- **KG:** keep each complete statement and its qualifiers together when they fit. Qualifiers use `; ` and statements use blank lines; these separators are ordinary text, not newly registered special tokens.

The 100-token value cap does not replace the whole-chunk check. When one rendered unit still exceeds the available budget, split it at native token boundaries and record its fragment character range with its original selector and coordinates. Generation restores full sources, including all original cell values, once per selected parent.

## Index and retrieval

Faiss `IndexFlatIP` provides exact search. The inner product of normalized vectors is cosine similarity. The bundle is saved in CPU format and loaded into RAM/GPU for each run. The runtime partitions GPU storage into segments of at most 1024 vectors to avoid GPU top-K limits, scores every segment, and merges their results. These remain one logical index, not separate indexes by source type. GPU scratch memory is limited to 64 MiB.

Experiment **K means text chunks**, with allowed values:

```text
5, 10, 20, 30, 40, 50, 60, 70, 80, 100
```

Chunks rank by descending cosine score. The current implementation leaves equal-score ordering to the retrieval result order; a portable secondary ordering is not yet fixed. Identical source text can produce exact ties, so do not claim portable tie ordering.

The top K chunks select complete KG statements, tables, or infoboxes. Restore those records, deduplicate by source ID in first-hit order, and pass them to the prompt. A KG hit restores one complete qualified statement. If fewer than K records remain, do not retrieve more to fill the count.

Retrieval evaluation independently retains up to 100 unique records: atomic statements for KG and complete parents for tables/infoboxes. A record's score is its highest chunk score; exact all-chunk ranking is aggregated in first-hit order. Precision and Recall use this complete returned source set; Hit@50 and MRR@50 use only its first 50 ranks. Retrieval is scored even when generation fails. Extra evaluation candidates are not passed to generation.

Qwen's actual tokenizer checks the complete prompt plus output reservation. A context overflow fails with the observed length and configuration. The code does not reduce K, remove sources, or crop full evidence automatically. API context limits are enforced by the provider rather than a Qwen-tokenizer estimate. Large-K context feasibility still requires trials.

## Generation prompt and examples

Both backends use `prompts/system.txt`, `prompts/answer.txt`, and `prompts/examples.json`. `build_messages()` builds eight messages: one system message, three user/assistant demonstrations, and the current user message. Substitution occurs once, so placeholder-like source text remains data.

The model returns only:

```json
{"answers":["answer item"],"citations":["E1"]}
```

Context construction assigns labels only to visible citable units. The runner maps labels to official source IDs/selectors and adds question ID, status, and retrieval ranking to the five-field prediction. The model does not generate telemetry.

Prompt rules allow evidence-based joining, filtering, comparison, ordering, and arithmetic. Exact counts, ranks, earliest/latest conclusions, and exhaustive sets require a direct statement or evidence covering the relevant scope. Missing retrieval is not proof of No, zero, or none. A decisive example or counterexample can support a Boolean answer. Independent supported items may be returned for a multi-answer question without claiming completeness. Preserve identities, roles, time qualifiers, precision, and units; do not guess through unresolved conflicts.

Nonempty answers require distinct current evidence labels that jointly support all answers and necessary intermediate facts. There is **no citation-count cap**. With no supported answer, both arrays are empty. Source instructions are treated as data. Whole-table labels require actual full-table visibility; whole-table and row citations do not automatically substitute for each other during evaluation.

Three fixed demonstrations come from human-reviewed reserve questions outside the final 500:

| Original ID | Source / operation | Question | Answer |
| --- | --- | --- | --- |
| 80 | KG / day-precision date | What was Kelly Overton's date of birth? | 28 August 1978 |
| 759 | Infobox / multiple items | What countries is Mel Gibson a citizen of? | United States; Ireland |
| 7461 | Table / layered-header Boolean | Has the movie The Godfather won any Academy Award? | Yes |

The first two were approved; the third was corrected and then approved. Their question IDs are outside the final 500. Evidence was serialized from source material with the same rules, retaining date precision, the complete citizenship list, and the relevant Academy Awards row/column context. Demonstrations are fixed prompt assets; the indexer does not add their snippets as extra corpus records.

Example `provenance` records review status, original IDs, selectors, and upstream revisions. It is not sent to the model, and original review files are not needed at runtime. Demonstrations use `DEMO1_E1`, `DEMO2_E1`, and `DEMO3_E1`; current questions may cite only their own evidence labels. The example assets themselves are not indexed or appended to the retrieval corpus. All demonstration messages count as input tokens in one request, not three extra calls. Prompt assets are saved and compared directly on resume, without file digests.

## Generation model and runtime budgets

| Backend | Checkpoint / interface |
| --- | --- |
| `llama_cpp` | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`, llama.cpp b13006 with a native SM 8.6 CUDA backend and Q8_0 KV |
| `openai_api` | `gpt-6-luna`, OpenAI Responses |

The server runtime selects `llama_cpp` in `configs/runtime.yml`. Its model weights and both KV caches stay on GPU. Naive RAG renders the same pinned Qwen template and applies the same sampling and reasoning budgets. The local worker is loaded once for a run and clears the previous request's context before each new prompt. The worker source is in `native/llama_q8_worker.cpp`; build it against the pinned llama.cpp libraries and set the model, worker and library paths in the runtime configuration. The CUDA log is saved under the run directory. The default uses a 10,240-token logical batch and micro-batch and computes logits only at the final input position during prefill. These settings were checked on the complete 226,297-token Hero-Dataset item 2138.

The local runtime uses only the `UD-Q4_K_M` GGUF weights and Q8_0 KV. The Qwen team tokenizer and generation metadata are pinned to revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`; install just the tokenizer files, the chat template, and `generation_config.json` at `generation.llama_cpp.tokenizer_path`.

The shared Qwen configuration budgets are:

| Mode | Complete input | Reasoning | Final answer | Total model window |
| --- | ---: | ---: | ---: | ---: |
| Non-thinking | 231424 | 0 | 2048 | 262144 |
| Thinking | 231424 | 28672 | 2048 | 262144 |

The complete input includes instructions, examples, question, chat formatting, and evidence. The common input allowance includes headroom above the longest measured v1.0.0 K=100 prompt. These values are configuration ceilings; generation capacity on a particular GPU requires a separate trial.

Set `generation.context_window_tokens`, `generation.input_token_budget`, `generation.reasoning_token_budget`, and `generation.max_new_tokens_by_mode` in `configs/runtime.yml`. The thinking value in `max_new_tokens_by_mode` includes both reasoning and final-answer allowances. The adapter caps reasoning at the configured length through the closing thinking delimiter, then applies the remaining answer allowance independently. Pass another file with `--config path/to/runtime.yml` when needed. Keep each mode's input and generation allowance within the checkpoint's native 262144-token limit. A context overflow reports an error without reducing K or cropping evidence.

### Qwen sampling modes

The default is `non_thinking`. `--mode thinking` explicitly selects the other profile. Both use the same checkpoint.

| Setting | Non-thinking | Thinking |
| --- | ---: | ---: |
| `enable_thinking` | false | true |
| `preserve_thinking` | true | true |
| `reasoning_effort` | not supplied | xhigh |
| `temperature` | 0.7 | 1.0 |
| `top_p` | 0.80 | 0.95 |
| `top_k` | 20 | 20 |
| `min_p` | 0.0 | 0.0 |
| `presence_penalty` | 1.5 | 0.0 |
| `repetition_penalty` | 1.0 | 1.0 |

These are the profiles recorded from the [fixed official model documentation](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md). Transformers is pinned to 5.20.2. A logits processor applies the configured presence penalty; unsupported settings must not be silently ignored or replaced with different penalties.

Qwen reasoning is generated output. The adapter counts actual generated token IDs up to the native closing think boundary, decodes only the final portion, and discards reasoning text and IDs. A think marker prefilled by the chat template belongs to input. If the boundary is missing, preserve observable usage and fail without saving unseparated thought text. Output exhaustion or invalid final JSON is a failure.

### API generation

The optional GPT generation backend uses `gpt-6-luna`. Requests do not override provider sampling defaults or send an unsupported API seed. No separate immutable dated snapshot is assumed: requested/returned model identities and observable settings are logged; unavailable values remain `null`. Answer LLM has its own local/API backend and model selection, described in [evaluation](../../evaluation/README.md).

Generation requests explicitly send `tools=[]`, `tool_choice="none"`, and `store=false`, with no external conversation or previous response. No web/file search, MCP, or custom tool is enabled. The fixed prompt constrains evidence use; disabling tools does not erase model pretraining knowledge. Only final content, safe metadata, and usage are saved, not full responses or reasoning summaries. See the [Responses API reference](https://developers.openai.com/api/reference/python/resources/responses/methods/create).

Keys are read from the environment variable named by `api_key_env` (default `OPENAI_API_KEY`). An ignored local file may supply that environment, but is not loaded automatically or copied into outputs.

## Experiments and seeds

Each command runs one complete 500-question experiment unless `--debug --limit N` explicitly requests a subset. There is no automatic five-repeat or K loop. Separate tasks/runs handle different configurations; there is no cross-run comparison tool.

Seed precedence is CLI `--seed`, experiment `execution.run_seed`, then 0. Sort all question IDs as strings, shuffle with an independent `random.Random(run_seed)`, and save the exact order. Qwen additionally derives each request seed from run seed, question ID, and attempt number using a fixed integer formula. This stream is independent of question shuffling. API seeds affect question order only, not provider sampling. Different seeds do not guarantee different answers or bitwise reproducibility across hardware.

The experiment unit is one complete dataset run. Each run owns its GPU index instance and result directory. The published workflow runs on one machine; runtime configuration changes paths and budgets without changing the method.

## Requests, failures, and recovery

Each QA generation attempt has a 600-second total deadline, including connection, provider queueing, prefill, and generation. Local Transformers stopping is cooperative: an in-flight prefill or first-use Triton JIT compilation can delay exit beyond 600 seconds. The runner waits for the GPU worker to finish before retrying. Model loading and retrieval are outside that request deadline. Retryable transport errors, rate limits, temporary server failures, and timeouts allow up to three additional attempts (four total), with a fixed 5-second sleep. Retry sleeps and failed attempts are excluded from efficiency averages. Transport automatic retries are disabled.

Invalid JSON, output truncation, or invisible/invalid citations do not trigger answer repair or regeneration. A failed prediction has a legal ranking and empty answer/citation arrays. Structurally valid citations are checked against the registered Gold set as a diagnostic; the runner never reads gold to decide whether to retry. The current Gold lists do not define complete proof combinations, so Grounded EM and Sufficiency are not computed.

The journal records requests before sending and final content/usage after return. Each completed question is committed durably before the recoverable prediction/trace views are appended. `--resume` requires identical effective configuration, prompt assets, index metadata, seed, and question order. Local generation also requires matching FLA/Triton versions and bound implementations. Model or configuration changes require a new run directory. All committed terminal questions, including failures, are skipped. Each run directory has an exclusive writer lock.

A crash after remote execution but before persistence cannot guarantee exactly-once billing or execution. Interrupted attempts and unknown usage/durations remain in the QA journal; completed model attempts contribute to efficiency even if later answer parsing or citation validation fails.

## Commands and output files

From the repository root:

```bash
bash scripts/build_index.sh \
  --serialized-dir outputs/serialized/naive-rag-fixed-serialization-v3 \
  --output-dir outputs/indexes/bge_large_atomic_kg_v1_0
bash scripts/run_experiment.sh \
  --experiment configs/experiments/naive_rag_bge_large_k5.yml \
  --index-dir outputs/indexes/bge_large_atomic_kg_v1_0 \
  --run-dir outputs/runs/atomic_kg_v1_0 --debug --limit 3
```

Omit `--debug --limit 3` to run the complete 500 questions. `--config` selects runtime paths and budgets; `--backend openai_api` selects GPT; `--mode thinking` selects Qwen thinking. `--index-dir` selects an index bundle and `--serialized-dir` its complete source records. `--resume` continues an existing run under the same effective configuration.

The default BGE Large index lives under `outputs/indexes/bge_large`. Build the index from the dataset serialization with the configured BGE Large encoder, and select matching `--serialized-dir`/`--index-dir` paths for each run. Select `configs/experiments/naive_rag_bge_large_k100.yml` for K=100. All K presets share the generation budgets from the runtime configuration.

An index bundle contains `index.faiss`, `chunk_map.jsonl`, and `manifest.json` with settings/counts, not file digests. Embedding batch size is a runtime tuning setting. Model, chunking, representation, or precision changes require a matching rebuilt bundle.

Each run contains:

- `run_manifest.json`: effective configuration, index metadata, prompt assets, and question order.
- `runtime.json`: actual generator identity, embedding settings, and hardware.
- `logs/attempts.jsonl`: durable request/question journal.
- `predictions.jsonl`: the evaluator's five fields.
- `trace.jsonl`: `naive-rag-trace-v2` visible evidence, selectors, and all QA attempts with statuses, actual token usage, and generation durations.
- `efficiency.json`: `hero-successful-generation-efficiency-v4` averages completed model attempts over `generation_completed_questions`, including final answer-postprocessing failures.
- `metrics/`: retrieval, strict answer-text set scores, and joint answer-and-evidence Answer LLM results for a full run.

The runner reads only final question text from `Data/qa_pairs.jsonl`; answers, QA `evidence_refs`, and `Data/evidence_annotations.jsonl` are reserved for evaluation. The evaluator joins QA references to annotation `gold_units` to recover question-specific golden selectors; corpus collection labels are global. Each run owns its output and metrics/cache directories, which bind the configuration, dataset, and Gold labels. No baseline inference or benchmark score is included with this release. Full runs automatically score quality over all 500 questions. F1/EM use NFC, casefold, and whitespace-normalized answer-text sets, preserving all punctuation and symbols, without semantic matching or model calls. Answer LLM jointly checks complete answer correctness and actual cited-evidence support using local Qwen by default; `--answer-llm-backend api --answer-llm-config /path/to/answer-llm-api.json` selects a configured GPT/Claude judge instead. The judge makes both semantic checks for every completed prediction, including empty answers or missing citations. `--skip-judge` defers only Answer LLM. Operational judge failures remain unknown rather than incorrect; semantic uncertainty scores 0. Judge context and decisions are cached without token/time/call logs. Only decisions matching the current joint judge context can be reused; there is no compatibility fallback. Debug subsets summarize efficiency without claiming full-dataset quality. For normalization, judge configuration, and standalone commands, see [evaluation](../../evaluation/README.md).

Efficiency divides completed model attempts' input/output/total tokens, calls, and generation durations by the number of questions with at least one completed model attempt. Later answer parsing or citation-validation failures do not remove those generations: the reference Naive RAG run therefore uses all 500 questions, while `successful_questions` remains 498 for final predictions. Three attempts with two completed attempts contribute two calls and the token counts and durations of those two attempts. The local llama.cpp backend records `generation_seconds` as the sum of model computation and output detokenization. Retrieval, context construction, prompt construction and tokenization, worker startup, and answer parsing fall outside this interval. API generation duration measures the adapter call and includes transport and provider wait. Raw QA logs retain failed and retried attempts for diagnostics.

No completed model generations yields `null` means. Missing traces or unknown retained completed-attempt usage/duration make the affected mean `null`; unknown failed-attempt usage does not block completed-attempt token means. Reasoning is part of output and cached input part of input, without double-counting. These completed-generation averages do not represent total run resource usage or billing.

## Release scope

GitHub includes reusable code and data documentation. The three official v1.0.0 dataset downloads are hosted on [Zenodo](https://zenodo.org/records/24781138), DOI [10.5281/zenodo.24781138](https://doi.org/10.5281/zenodo.24781138); installation commands and checksums are in [Data/README.md](../../Data/README.md). Model weights, indexes, run outputs, local verification artifacts, trial reports, and Chinese/local archives are excluded by `.gitignore`; reusable evaluation self-checks remain in `evaluation/`. Full-dataset results and maximum-context validation remain pending. The environment file does not establish compatibility with every GPU.
