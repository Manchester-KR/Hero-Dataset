# Hero Dataset evaluation

The evaluator loads [Hero Dataset v1.0.0](https://zenodo.org/records/24781138), the initial release published on 3 December 2026: 500 questions and 665 answer items, with one complete qualified statement per KG record. Install the complete release using the [data instructions](../Data/README.md). Questions, answers, and question-specific `evidence_refs` are in `Data/qa_pairs.jsonl`. `Data/evidence_annotations.jsonl` joins those references to precise `gold_units`, provenance, and global collection labels. Corpus files are `Data/data_repository/kg.jsonl`, `tables.jsonl`, and `infoboxes.jsonl`.

KG evidence uses content-derived `kg:sha256:…` IDs and the selector `{"unit":"statement"}`. Tables and infoboxes use complete record IDs and fine selectors. Collection labels do not determine question-specific relevance. Keep QA, annotations, corpus files, and predictions bound to the same complete dataset.

The Gold binding is `human-curated-final500-2026-11-25-atomic-kg-v1.0.0`. Use a metrics parent directory such as `outputs/v1_0-evaluation/metrics`; the Answer LLM cache is stored beside `metrics/` and bound to the dataset and judge configuration. Baseline inference was not run for this release, and no benchmark scores are published. Without `--answer-llm`, retrieval and F1/EM are computed without model calls; Answer LLM remains unevaluated.

## Files and commands

| File | Purpose |
| --- | --- |
| `score.py` | Offline input validation and retrieval/answer-set scoring |
| `answer_matcher.py` | Strict answer-text extraction and normalization |
| `run.py` | Evaluation CLI and optional Answer LLM orchestration |
| `answer_llm.py`, `judge.py`, `answer_llm_prompt.txt` | Joint answer-and-evidence judge, local/API backends, and reusable cache |
| `summarize.py` | Per-run efficiency accounting |

Run from the repository root. A new metrics output directory must be absent or empty:

```bash
bash scripts/evaluate.sh \
  --predictions /path/to/predictions.jsonl \
  --output-dir outputs/runs/my-evaluation/metrics
```

This computes retrieval and strict answer-set scores without model calls. To add Answer LLM using the existing local Qwen checkpoint and runtime budgets:

```bash
bash scripts/evaluate.sh \
  --predictions /path/to/predictions.jsonl \
  --output-dir outputs/runs/my-evaluation/metrics \
  --answer-llm --answer-llm-backend local \
  --answer-llm-config configs/runtime.yml
```

The default judge backend is `local`. For an API judge, create an API configuration JSON; it contains the environment variable name, never the key:

```json
{
  "protocol": "openai_responses",
  "model_id": "your-model-id",
  "base_url": "https://api.openai.com/v1",
  "api_key_env": "OPENAI_API_KEY",
  "max_output_tokens": 1024
}
```

For native Claude, use `"protocol": "anthropic_messages"`, `"base_url": "https://api.anthropic.com/v1"`, your chosen Claude model ID, and `"api_key_env": "ANTHROPIC_API_KEY"`. Set the named environment variable before running. `max_output_tokens` is optional and defaults to 1024.

```bash
bash scripts/evaluate.sh \
  --predictions /path/to/predictions.jsonl \
  --output-dir outputs/runs/my-api-evaluation/metrics \
  --answer-llm --answer-llm-backend api \
  --answer-llm-config /path/to/answer-llm-api.json
```

Use `--run-dir /path/to/run` instead of `--predictions`/`--output-dir` to evaluate an existing baseline run; the same judge options apply. `--data-dir` selects a corpus location for standalone predictions. Full baseline runs automatically use local Qwen for Answer LLM unless `--skip-judge` is set; baseline commands also accept `--answer-llm-backend` and `--answer-llm-config`. Debug subsets report efficiency and skip full-500 quality scoring.

## Inputs

JSONL contains one question per line. IDs must be strings; omitted `status` defaults to `completed`, and omitted arrays default to empty.

```json
{"question_id":"9","status":"completed","retrieved_record_ids":["kg:sha256:a622d12347e7c8f9352a9e45bf9263df69727dd3a54d4bc63a42bdf325f71c22"],"answers":["English"],"citations":[{"source_record_id":"kg:sha256:a622d12347e7c8f9352a9e45bf9263df69727dd3a54d4bc63a42bdf325f71c22","selector":{"unit":"statement"}}]}
```

This example cites the released original-language statement for Encanto. A complete submission still contains all 500 questions.

- `retrieved_record_ids`: up to 100 unique corpus IDs in ranked order. Use atomic KG `record_uid` and complete table/infobox `evidence_id`, retaining suffixes such as `@occ`. Invalid IDs or duplicate ranks reject the submission; ranks are not repaired.
- `answers`: independent answer texts, supplied as strings or answer objects. F1/EM compare their text with QA gold labels; IDs do not establish aliases.
- `answer_text`: optional complete final answer string for Answer LLM. If absent, the evaluator renders `answers`. It does not change F1/EM. Do not include reasoning text.
- `citations`: source IDs with valid fine-grained selectors, without a count limit. They need not occur in the ranking. Their actual contents are resolved and supplied to the Answer LLM judge, which decides support jointly with answer correctness, including when no citations were supplied.
- `status`: `completed`, `failed`, `timeout`, or `refused`. Non-completed and missing predictions receive zero on answer metrics. Retrieval still scores any retained legal ranking independently of generation status; missing or empty rankings score zero.

Failures must remain structurally valid. The baseline retains legal rankings and writes empty answer/citation arrays on failure.

Selectors use zero-based positions:

| Source | Selector |
| --- | --- |
| KG | `{"unit":"statement"}`; the source ID already identifies the complete statement |
| Table row | `{"unit":"table_row","row_index":2}` |
| Whole table | `{"unit":"whole_table"}` |
| Infobox field | `{"unit":"infobox_field","field":"Language","field_occurrence":0}`; optional `row_index` must agree |
| Image-caption row | `{"unit":"infobox_row","row_index":0}`, indexed in stored `rows` |

A whole-table citation is structurally legal for any corpus table, but a method may return it only when the complete table was visible; retain that context in traces. Legal references outside this question's registered Gold appear in `unconfirmed_citation_keys`; they remain eligible for Answer LLM judging based on their contents, without automatic rejection for missing a Gold match. Row, table, field, and caption selectors remain distinct.

## Quality metrics

All seven columns are computed per question, macro-averaged over the fixed 500 questions, and multiplied by 100. Gold retrieval records are each question's deduplicated `source_record_id` values: atomic statements for KG, complete parents for tables and infoboxes. Precision and Recall use the complete returned source set, with no rank cutoff; they are not calculated from pooled counts across questions. The submission limit remains 100 unique records.

| Family | Columns | Per-question definition |
| --- | --- | --- |
| Precision | `Precision` | Gold records in the complete returned set divided by the returned-record count; 0 for an empty return |
| Recall | `Recall` | Gold records in the complete returned set divided by this question's Gold-record count; 0 for an empty return |
| Hit | `Hit@50` | 1 if any of the first 50 returned records is Gold; otherwise 0 |
| MRR | `MRR@50` | Reciprocal rank of the first Gold record within the first 50 returned records; otherwise 0 |
| Answer Set F1 | `Answer Set F1` | `2 * overlap / (predicted_count + gold_count)` for normalized text sets |
| Answer Set EM | `Answer Set EM` | 1 when normalized predicted/gold text sets are equal; otherwise 0 |
| Answer LLM | `Answer LLM` | Complete answer matches all gold answers AND the cited evidence supports every answer under the question's conditions: 1; either check fails: 0 |

Useful-evidence labels are not guaranteed exhaustive: unregistered sources can still be valid. Precision/Recall measure agreement with registered records, not proof completeness. Retrieving a table/infobox parent does not establish that all of its units support the answer. Canonical KG content is disjoint across collections, but qualifier variants or semantically equivalent facts can still support an answer. The schema does not specify required proof combinations, so Sufficiency and Grounded EM remain unavailable; retrieving or citing every Gold unit is not a substitute.

### Strict F1/EM normalization

Matching version `normalized_text_v2` applies Unicode NFC, casefold, whitespace collapse, and trimming to each answer text. All punctuation and symbols are preserved. Compare sets: answer order and duplicate normalized texts do not matter, and normalized-empty items are ignored.

There is no alias lookup, ID matching, numeric/date parsing, or unit conversion. Punctuation differences remain literal: `1.5` differs from `15`, `-1` from `1`, and `10²` from `102`. `93 minutes` and `5580 seconds` also differ.

### Answer LLM

This is the only model-based metric. The selected local Qwen or API model receives the question, the complete prediction text, the original structured predicted answers, all QA gold answer labels, and the contents actually identified by the prediction's citations. It returns only raw `equivalent` or `different`, without JSON or a reason. `equivalent` requires both complete answer correctness and evidence that jointly supports all answers and necessary intermediate facts under the question's conditions. Each citation must contribute valid support; redundant or alternative support is allowed. The prompt instructs the judge to reject missing/extra answers, unrelated or insufficient evidence, wrong conditions, and semantic uncertainty. Every completed prediction is submitted to the judge, including empty answers or missing citations. Python only parses and validates references, resolves contents, assembles the prompt, and reads the returned label; no answer-string or Gold-reference match decides this metric. Missing or unsuccessful predictions still receive zero under the submission-completion protocol.

Citation contents are read from the frozen public corpus. A KG citation includes its complete statement and qualifiers; a table-row citation includes only that row with its headers and source context; a whole-table citation includes every row; an infobox citation includes only the selected field or caption with page and heading context. Entity, property, and unit labels come from the public corpus registry used by the source serializers. The judge does not receive uncited rows or fields, registered Gold evidence, or collection labels to fill support gaps. It does not retrieve additional sources or use external knowledge. Unregistered valid alternatives may pass. This is a model-based assessment of support, not a proof-completeness guarantee or a replacement for Gold-based Sufficiency/Grounded EM.

The local judge reuses the method’s `non_thinking` sampling profile: `enable_thinking=false`, `do_sample=true`, temperature 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5, and repetition penalty 1.0. Seed is fixed to 0; judge output is capped at 16 tokens, within the runtime budgets. Sampling settings are bound to the decision cache; changing them requires a fresh cache context.

Only `equivalent` and `different` are accepted. Other outputs, including `uncertain`, are invalid and are never translated into a score. Operational errors, timeouts, and invalid output remain pending with `null` scores; inability to run a judge is not an incorrect answer. If a completed question remains unresolved, aggregate Answer LLM is `null`; retrieval and F1/EM remain available. Missing or failed method predictions still contribute zero in the full denominator.

Cache context binds the question, complete prediction fields, gold answers, selected citation contents and context, corpus fingerprint, prompt/version, backend, model, and runtime configuration. Pair keys are SHA-256 hashes of this complete judgment input. The current evaluator uses scorer `hero-quality-scorer-v13` and judge version `hero-answer-evidence-v5-en`, with model-only semantic judgments for every completed prediction. Only the current joint evaluator and its `strict_binary_label` output contract are supported. A mismatched cache is rejected, without conversion or fallback; use a fresh cache path or run directory and recompute Answer LLM. The dataset remains v1.0.0 because its contents have not changed. Compare Answer LLM results only with the same metric version and judge configuration; scores from an earlier rule or another judge are not interchangeable. Only judge context and binary decisions are cached; judge calls, tokens, time, and cost statistics are not logged.

## Outputs and self-checks

- `summary.json`: seven quality columns, missing/failed counts, `answer_llm_status`, and `pending_answer_llm_questions`.
- `per_question.jsonl`: all 500 results, normalized answer counts, and unconfirmed citation keys.
- `run_manifest.json`: input/data/evaluator bindings and `answer_llm_context` when judging runs.
- `validation_errors.json`: rejected submission locations/reasons; no official score is produced.
- `answer_llm_cache.json`: reusable judge decisions in the metrics directory's parent.

Without requested judging, unresolved Answer LLM is `not_evaluated`; a requested but unresolved judge reports `pending` and overall `pending_answer_llm`. Exit codes: 0 for completed scoring, 2 for input/data/configuration errors, 3 for pending Answer LLM.

Run the local self-checks without model inference:

```bash
conda run --no-capture-output -n Hero python -B evaluation/check_metrics.py
conda run --no-capture-output -n Hero python -B evaluation/check_answer_llm.py
conda run --no-capture-output -n Hero python -B evaluation/check_integration.py
```

## Efficiency, traces, and recovery

Efficiency schema `hero-successful-generation-efficiency-v4` reports three families: `LLM Tokens per Question` (mean input/output/total), `LLM Calls per Question`, and `LLM Generation Time per Question`. Its denominator, `generation_completed_questions`, counts questions with at least one completed model-generation attempt, including those whose subsequent answer parsing or citation validation fails. `successful_questions` and `failed_questions` separately describe final prediction status. Thus, all 500 Naive RAG questions contribute to efficiency even though two final predictions failed postprocessing. With no completed model generations, all efficiency means are `null`. Quality metrics still use all 500 questions.

For each question, sum only generation attempts with status `completed`: their actual input/output/total tokens, calls, and generation durations. Three attempts with two completed attempts contribute two calls and only those two attempts' tokens/time. Count prompt examples and chat wrapping in input; cached input is part of input and reasoning is part of output, neither added twice. Retain reasoning counts only, never thought text or reconstructable token IDs.

For the local Naive RAG and BM25 + FiD baselines, `generation_seconds` is the sum of model computation and conversion of output token IDs to text. Retrieval, context construction, prompt construction and tokenization, model startup, and final answer postprocessing are outside this interval. The local backend records both component times. For an API backend, generation duration measures the adapter call and includes transport and provider wait. Failed-call time and retry sleeps do not contribute to the efficiency summary.

Run/trace schema versions `naive-rag-run-v2` and `naive-rag-trace-v2` retain all QA attempts, including failed/retried attempts' statuses, token usage, and generation durations; filtering changes the summary only. Unknown failed-attempt usage does not block completed-attempt token means. Missing traces or unknown usage/duration for retained completed attempts make the affected mean `null`; never replace unknowns with zero.

Each QA generation attempt has a 600-second deadline and at most three additional attempts after retryable failures, each preceded by a fixed 5-second sleep. Answer LLM judging uses a separate 60-second deadline per attempt. Invalid JSON, truncation, or invalid/invisible citations fail without repair calls or Gold-guided retries. A durable attempt/question journal supports identical-configuration resume and skips committed terminal questions. Remote execution before a crash cannot guarantee exactly-once execution or billing. See the [baseline runtime](../baseline/naive_rag/README.md) for hardware, seed, and cooperative-timeout details.
