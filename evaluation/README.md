# HERO-QA evaluation

Hero Dataset V1.1.1 retains the 500 questions, 665 answer items and split labels from v1.1.0. The evaluator recognizes the official V1.1.1 files by their combined SHA-256 fingerprint. The data format remains 1.1.0. Earlier v1.1.0 and v1.0.0 files remain readable. Use a fresh evaluation directory and Answer LLM cache for each release. The prediction file determines which questions are scored. Each submitted ID counts once, including explicit failures. Omitted IDs are excluded.

Install the [complete release](../Data/README.md#download-and-installation). The evaluator reads each question’s confirmed answers and Golden Evidence references from **QA Pairs**. It follows those references through **Evidence Annotations** to the **Data Corpus**. See the [file and selector guide](../Data/README.md#how-to-read-the-annotations).

Keep three parts of a prediction separate. The **ranking** lists retrieved source records. The **answer set** contains the predicted answers. **Citations** select the content offered as support. A correct answer can have insufficient support, and a retrieved record can contain both relevant and irrelevant content.

Run evaluation through `bash scripts/evaluate.sh`. Without `--answer-llm`, retrieval and Answer Set EM are computed without model calls; Answer LLM remains unevaluated. The evaluator and judge version values recorded in output metadata identify scoring protocols, not executable filenames.

## Files and commands

| File | Purpose |
| --- | --- |
| `score.py` | Input validation, source record retrieval metrics and Answer Set EM |
| `answer_matcher.py` | Strict answer-text extraction and normalization |
| `run.py` | Evaluation CLI and optional Answer LLM orchestration |
| `answer_llm.py`, `judge.py`, `answer_llm_prompt.txt` | Joint answer-and-evidence judge, local/API backends, and reusable cache |
| `summarize.py` | Per-run efficiency accounting |

Run from the repository root after installing the baseline environment and dataset. Choose a new output directory when upgrading from earlier scoring versions. Keep the parent directory free of incompatible judge caches. For example:

```bash
bash scripts/evaluate.sh \
  --predictions /path/to/predictions.jsonl \
  --output-dir outputs/runs/my-evaluation/metrics
```

To add Answer LLM, prepare the local Qwen model and worker described in the [baseline instructions](../baseline/naive_rag/README.md), then repeat the command with judging enabled:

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

The same output directory can be reused when its evaluation manifest matches the predictions path, dataset, and evaluator. Repeat the judging command to finish pending questions; completed cached decisions are reused. A nonempty directory without a matching manifest is rejected. Use a separate output parent for a different dataset or judge configuration.

For a baseline run containing its run manifest, predictions, and traces, use `--run-dir`:

```bash
bash scripts/evaluate.sh --run-dir outputs/runs/my-run \
  --answer-llm --answer-llm-config configs/runtime.yml
```

This also summarizes generation efficiency. `--data-dir` selects the corpus location for standalone predictions; baseline runs use their recorded data location. Naive RAG runs automatically score quality and use local Qwen for Answer LLM unless `--skip-judge` is set. Both entry points score any nonempty subset, including debug runs. The run manifest supplies the data location. Its planned question order does not determine the score.

### Ranking cutoff

Use `--k` (alias `--rank-k`) with any positive integer on either evaluation entry point. The default is 50. For example:

```bash
bash scripts/evaluate.sh --run-dir outputs/runs/my-run --k 10
```

This reports `Hit@10` and `MRR@10` in `metrics_k10/`. The default cutoff uses `metrics/`. For standalone predictions, choose a different `--output-dir` for each cutoff. The summary and evaluation manifest record `rank_cutoff`. If the ranking is shorter than K, all available ranks count. Changing K does not rerun retrieval, change generator inputs, or truncate Precision and Recall.

## Inputs

JSONL contains one question per line. IDs must be strings; omitted `status` defaults to `completed`, and omitted arrays default to empty.

```json
{"question_id":"9","status":"completed","retrieved_record_ids":["kg:sha256:a622d12347e7c8f9352a9e45bf9263df69727dd3a54d4bc63a42bdf325f71c22"],"answers":["English"],"citations":[{"source_record_id":"kg:sha256:a622d12347e7c8f9352a9e45bf9263df69727dd3a54d4bc63a42bdf325f71c22","selector":{"unit":"statement"}}]}
```

This example cites the released original-language statement for Encanto. This single row is a valid submission. Empty files, duplicate question IDs and unknown question IDs are rejected.

- `retrieved_record_ids`: unique corpus IDs in ranked order. Use the KG statement’s `record_uid` and complete table/infobox `evidence_id`, retaining suffixes such as `@occ`. Invalid IDs or duplicate ranks reject the submission; ranks are not repaired.
- `answers`: independent answer texts, supplied as strings or answer objects. Answer Set EM compares their text with confirmed answer labels; IDs do not establish aliases.
- `answer_text`: optional complete final answer string for Answer LLM. If absent, the evaluator renders `answers`. It does not change Answer Set EM. Do not include reasoning text.
- `citations`: source IDs with valid fine-grained selectors, without a count limit. They need not occur in the ranking. Their actual contents are resolved and supplied to the Answer LLM judge, which decides support jointly with answer correctness, including when no citations were supplied.
- `status`: `completed`, `failed`, `timeout`, or `refused`. Submitted non-completed predictions count in the denominator and receive zero on answer metrics. Retrieval still scores any retained legal ranking independently of generation status; missing or empty rankings score zero.

Failures must remain structurally valid. The baseline retains legal rankings and writes empty answer/citation arrays on failure.

Selectors use zero-based positions:

| Source | Selector |
| --- | --- |
| KG statement | `{"unit":"statement"}`; the source ID already identifies the complete statement |
| Table row | `{"unit":"table_row","row_index":2}` |
| Whole table | `{"unit":"whole_table"}` |
| Infobox key–value pair | `{"unit":"infobox_field","field":"Language","field_occurrence":0}`; optional `row_index` must agree |
| Image-caption row | `{"unit":"infobox_row","row_index":0}`, indexed in stored `rows` |

Use a whole-table citation only when the model saw the complete table. Retain that context in the trace. Citations outside the question’s Golden Evidence appear in `unconfirmed_citation_keys`. Answer LLM can accept them when their content supports the answer. A whole table and a specific row have different selectors, as do an infobox key–value pair and an image caption.

## Quality metrics

The paper defines retrieval relevance for **data segments** in $E_g(q)$, including KG statements, table rows, and infobox key–value pairs. The [released scorer](score.py) evaluates **source records**. For each question it resolves the verified references to distinct `source_record_id` values. These are the relevant records for that question. The global `golden_evidence` collection alone cannot determine relevance.

For example, if two verified rows belong to the same table, the released scorer counts one relevant record. Retrieving that table earns one hit even if the system never cites either row. Use the same scoring unit when comparing results.

Each metric is computed per question, averaged across submitted IDs and reported as a percentage. Precision and Recall use all returned records. Hit and MRR use the first K. An empty ranking scores zero on all four retrieval metrics.

| Family | Columns | Per-question definition |
| --- | --- | --- |
| Precision | `Precision` | Relevant records in the complete returned set divided by the returned-record count; 0 for an empty return |
| Recall | `Recall` | Relevant records in the complete returned set divided by the number of relevant records for this question; 0 for an empty return |
| Hit | `Hit@K` | 1 if any of the first K returned records is relevant; otherwise 0 |
| MRR | `MRR@K` | Reciprocal rank of the first relevant record within the first K returned records; otherwise 0 |
| Answer Set EM | `Answer Set EM` | 1 when normalized predicted and confirmed answer sets are equal; otherwise 0 |
| Answer LLM | `Answer LLM` | Complete answer matches all confirmed answers AND the cited evidence supports every answer under the question's conditions: 1; either check fails: 0 |

Retrieval metrics measure agreement with verified references. Other records may also support an answer. The annotations do not specify which combinations of segments are sufficient, so the evaluator does not report Sufficiency or Grounded EM.

### Strict### Strict Answer Set EM normalization

Normalization applies Unicode NFC, casefold, whitespace collapse, and trimming to each answer text. All punctuation and symbols are preserved. Compare sets: answer order and duplicate normalized texts do not matter, and normalized-empty items are ignored.

There is no alias lookup, ID matching, numeric/date parsing, or unit conversion. Punctuation differences remain literal: `1.5` differs from `15`, `-1` from `1`, and `10²` from `102`. `93 minutes` and `5580 seconds` also differ.

### Answer LLM

This is the only model-based metric. The selected local Qwen or API model receives the question, the complete prediction text, the original structured predicted answers, all confirmed answer labels, and the contents actually identified by the prediction's citations. It returns only raw `equivalent` or `different`, without JSON or a reason. `equivalent` requires both complete answer correctness and evidence that jointly supports all answers and necessary intermediate facts under the question's conditions. Each citation must contribute valid support; redundant or alternative support is allowed. The prompt instructs the judge to reject missing/extra answers, unrelated or insufficient evidence, wrong conditions, and semantic uncertainty. Every completed prediction is submitted to the judge, including empty answers or missing citations. The evaluator resolves citations and parses the decision. Submitted failures receive zero on answer metrics.

The judge sees the full statement with qualifiers for a KG citation, the selected row with headers and context for a row citation, or all rows for a whole-table citation. Infobox citations include the selected key–value pair or image caption with page and heading context. Labels come from the corpus registry. The judge receives no additional retrieval results, Golden Evidence annotations or collection labels. It can accept valid alternative support.

The local judge reuses the method’s `non_thinking` sampling profile: `enable_thinking=false`, `do_sample=true`, temperature 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5, and repetition penalty 1.0. Seed is fixed to 0; judge output is capped at 16 tokens, within the runtime budgets. Sampling settings are bound to the decision cache; changing them requires a fresh cache context.

Only `equivalent` and `different` are accepted. Other outputs, including `uncertain`, are invalid and are never translated into a score. Inference errors, timeouts, and invalid output remain pending with `null` scores. If a completed question remains unresolved, aggregate Answer LLM is `null`; retrieval and Answer Set EM remain available. Submitted failures contribute zero. Invalid configuration, missing credentials or model artifacts, and initialization errors stop evaluation with an error instead of producing pending scores.

Cached decisions are bound to the question, complete prediction fields, confirmed answers, selected citation contents, dataset, prompt, backend, model, and runtime configuration. A mismatched context is rejected. Compare Answer LLM results only with the same evaluator version and judge configuration. Only judge context and binary decisions are cached; judge calls, tokens, time, and cost statistics are not logged.

## Evaluate the paper’s 228-question subset

This selects the paper’s question IDs. Retrieval scores still use the source record protocol described above. Keep the complete V1.1.1 data installed. Submit predictions for the same 82 dev and 146 test IDs for each method. Include explicit failure rows so every method has the same denominator. A 228-row prediction file can be scored directly with the standard command above. For a full run, first select the predictions by ID. Run this from the repository root with `run_dir` set to the baseline directory:

```bash
python - "$run_dir" <<'PYTHON'
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
with open("Data/qa_pairs.jsonl", encoding="utf-8") as f:
    ids = {q["question_id"] for q in map(json.loads, f) if q["source_split"] in ("dev", "test")}
with (run / "predictions.jsonl").open(encoding="utf-8") as f:
    rows = [r for r in map(json.loads, f) if r["question_id"] in ids]
assert len(rows) == len(ids) == 228 and {r["question_id"] for r in rows} == ids
with (run / "dev-test.jsonl").open("x", encoding="utf-8") as f:
    for row in rows:
        print(json.dumps(row), file=f)
PYTHON
bash scripts/evaluate.sh --predictions "$run_dir/dev-test.jsonl" --output-dir "$run_dir/dev-test-metrics"
```

For Naive RAG, append `--answer-llm` to the scoring command. Leave it off for both FiD methods. To include efficiency, use a fresh run directory with the selected predictions named `predictions.jsonl`, the original `trace.jsonl` and `run_manifest.json`, then evaluate with `--run-dir`.

## Outputs and self-checks

- `summary.json`: six quality columns, the denominator (`questions`, equal to `received_questions`), lookup-set size (`reference_questions`), `unsuccessful_questions`, `answer_llm_status`, and `pending_answer_llm_questions`.
- `per_question.jsonl`: one result per prediction in input order, normalized answer counts, and unconfirmed citation keys.
- `run_manifest.json`: input/data/evaluator bindings and `answer_llm_context` when judging runs.
- `validation_errors.json`: rejected submission locations/reasons; no official score is produced.

`answer_llm_cache.json` stores reusable judge decisions in the metrics directory's parent.

Without requested judging, unresolved Answer LLM is `not_evaluated`; a requested but unresolved judge reports `pending` and overall `pending_answer_llm`. Exit codes: 0 for completed scoring, 2 for input/data/configuration errors, 3 for pending Answer LLM.

Run the local self-checks without model inference:

```bash
conda run --no-capture-output -n Hero python -B evaluation/check_metrics.py
conda run --no-capture-output -n Hero python -B evaluation/check_answer_llm.py
conda run --no-capture-output -n Hero python -B evaluation/check_integration.py
```

## Efficiency

Efficiency reports three families: `LLM Tokens per Question` (mean input and output counts separately), `LLM Calls per Question`, and `LLM Generation Time per Question`. Its denominator, `generation_completed_questions`, counts questions with at least one completed model-generation attempt, including those whose subsequent answer parsing or citation validation fails. `successful_questions` and `failed_questions` separately describe final prediction status. With no completed model generations, all efficiency means are `null`. Only traces matching submitted question IDs are included. Quality metrics use every submitted question, including failures.

For each question, sum only generation attempts with status `completed`: their actual input and output tokens, calls, and generation durations. Three attempts with two completed attempts contribute two calls and only those two attempts' tokens/time. Count prompt examples and chat wrapping in input; cached input is part of input and reasoning is part of output, neither added twice. Retain reasoning counts only, never thought text or reconstructable token IDs.

For the local Naive RAG and BM25 + FiD baselines, `generation_seconds` is the sum of model computation and conversion of output token IDs to text. Retrieval, context construction, prompt construction and tokenization, model startup, and final answer postprocessing are outside this interval. The local backend records both component times. For an API backend, generation duration measures the adapter call and includes transport and provider wait. Failed-call time and retry sleeps do not contribute to the efficiency summary.

Run traces retain all QA attempts, including failed/retried attempts' statuses, token usage, and generation durations; filtering changes the summary only. Unknown failed-attempt usage does not block completed-attempt token means. Missing traces or unknown usage/duration for retained completed attempts make the affected mean `null`; never replace unknowns with zero.

Naive RAG's attempt journal supports identical-configuration resume and skips committed terminal questions. Invalid JSON, truncation, or invalid/invisible citations fail without repair calls or annotation-guided retries. See the [baseline runtime](../baseline/naive_rag/README.md) for request deadlines, retry rules, and resume commands. Answer LLM has a separate 60-second deadline per attempt and retries retryable failures at most three times, waiting 5 seconds between attempts.
