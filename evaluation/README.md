# HERO-QA evaluation

The evaluator identifies [HERO-QA v1.0.0](https://doi.org/10.5281/zenodo.25287996) by the combined SHA-256 fingerprint of the five extracted files. Other inputs are labeled `custom`. Each submitted question ID counts once, including explicit failures. Omitted IDs are excluded.

Install the [complete release](../Data/README.md#download-and-installation). The evaluator reads each question’s confirmed answers and Golden Evidence references from **QA Pairs**. It follows those references through **Evidence Annotations** to the **Data Corpus**. See the [file and selector guide](../Data/README.md#how-to-read-the-annotations).

Keep three parts of a prediction separate. The **ranking** lists retrieved data segments. The **answer set** contains the predicted answers. **Citations** select the content offered as support. A correct answer can have insufficient support, and a retrieved record can contain both relevant and irrelevant content.

If your predictions contain only `retrieved_record_ids`, [recover segment rankings](#recover-segment-rankings-from-archived-runs) from the original retrieval outputs. A table or infobox ID alone cannot identify a row or field.

Run evaluation through `bash scripts/evaluate.sh`. By default, retrieval and Answer Set EM are computed without model calls. Add `--ae-match` to check cited evidence with Qwen3.8-27B for exact answer sets.

## Files and commands

| File | Purpose |
| --- | --- |
| `score.py` | Input validation, segment retrieval metrics and Answer Set EM |
| `segments.py` | Corpus eligibility and question-specific gold segment IDs |
| `export_segments.py` | Recover segment rankings from archived baseline hits or chunk coverage |
| `answer_matcher.py` | Strict answer-text extraction and normalization |
| `run.py` | Evaluation CLI and optional AE-Match orchestration |
| [`ae_match/`](ae_match/README.md) | Evidence rendering, local Qwen3.8-27B judge, [prompt](ae_match/prompt.txt) and decision caches |
| `summarize.py` | Per-run efficiency accounting |

Run from the repository root after installing the baseline environment and dataset. Choose a new output directory for each run.

```bash
bash scripts/evaluate.sh \
  --predictions /path/to/predictions.jsonl \
  --output-dir outputs/runs/my-evaluation/metrics
```

To add AE-Match, prepare the local Qwen model and worker described in the [baseline instructions](../baseline/naive_rag/README.md), then repeat the command with judging enabled:

```bash
bash scripts/evaluate.sh \
  --predictions /path/to/predictions.jsonl \
  --output-dir outputs/runs/my-evaluation/metrics \
  --ae-match \
  --ae-match-config configs/runtime.yml
```

Repeat the command to finish pending judgments. The evaluator reuses decisions only for matching inputs, prompt, dataset and judge configuration. Use a fresh output directory when changing the evaluator version, predictions path, rank cutoff or judge configuration.

For a baseline run containing its run manifest, predictions, and traces, use `--run-dir`:

```bash
bash scripts/evaluate.sh --run-dir outputs/runs/my-run \
  --ae-match --ae-match-config configs/runtime.yml
```

This also summarizes generation efficiency. `--data-dir` selects the corpus location for standalone predictions; baseline runs use their recorded data location. Naive RAG runs automatically score quality and use local Qwen for AE-Match unless `--skip-judge` is set. Both entry points score any nonempty subset, including debug runs. The run manifest supplies the data location. Its planned question order does not determine the score.

### Ranking cutoff

Use `--k` (alias `--rank-k`) with any positive integer on either evaluation entry point. The default is 50. For example:

```bash
bash scripts/evaluate.sh --run-dir outputs/runs/my-run --k 100
```

This reports `Precision@100`, `Recall@100`, `Hit@100` and `MRR@100` in `metrics_k100/`. The default cutoff uses `metrics/`. For standalone predictions, choose a different `--output-dir` for each cutoff. The summary and evaluation manifest record `rank_cutoff`. Changing K only affects retrieval scores. It does not rerun retrieval or change the evidence used for answer generation or judging.

## Inputs

JSONL contains one question per line. IDs must be strings; omitted `status` defaults to `completed`, and omitted arrays default to empty.

```json
{"question_id":"9","status":"completed","retrieved_segment_ids":["kg:sha256:a622d12347e7c8f9352a9e45bf9263df69727dd3a54d4bc63a42bdf325f71c22"],"answers":["English"],"citations":[{"source_record_id":"kg:sha256:a622d12347e7c8f9352a9e45bf9263df69727dd3a54d4bc63a42bdf325f71c22","selector":{"unit":"statement"}}]}
```

This example cites the released original-language statement for Encanto. This single row is a valid submission. Empty files, duplicate question IDs and unknown question IDs are rejected.

- `retrieved_segment_ids` lists the serializer’s `unit_id` strings in rank order, with no length limit. A missing or empty list scores zero for retrieval. Invalid IDs and unknown submission fields reject the file. Complete table or infobox IDs alone cannot identify a segment.
- `answers`: independent answer texts, supplied as strings or answer objects. Answer Set EM compares their text with confirmed answer labels; IDs do not establish aliases.
- `answer_text` is optional display text. Both answer metrics use `answers`.
- `citations` select evidence by source ID and selector, with no count limit. The evaluator resolves the cited content independently of ranking depth. An exact prediction without citations receives zero on AE-Match when enabled.
- `status`: `completed`, `failed`, `timeout`, or `refused`. Submitted non-completed predictions count in the denominator and receive zero on answer metrics. Retrieval still scores any retained legal ranking independently of generation status; missing or empty rankings score zero.

Failures must remain structurally valid. The baseline retains legal rankings and writes empty answer/citation arrays on failure.

### Segment IDs

Preserve the full source ID, including any `@occ` suffix. Use these forms, with zero-based coordinates.

| Source | Segment ID | Example |
| --- | --- | --- |
| KG | `record_uid` of the statement | The `kg:sha256:…` ID in the example above |
| Table | `<evidence_id>#row=<row_index>` | `table:101407:1278672340:0#row=0` |
| Infobox | `<evidence_id>#field=<encoded_field>&occurrence=<field_occurrence>` | `info:62975109:1280037512:0#field=Language&occurrence=0` |

For tables, index the stored `rows` array, excluding headers. For infoboxes, encode the original field with Python’s `urllib.parse.quote(field, safe="")`. Count previous rows with exactly the same field name, including headings and empty values, before filtering. For example, the second occurrence of `A/B` uses `#field=A%2FB&occurrence=1`. Equal text at different coordinates represents different segments.

### Citation selectors

Citations use a source ID and a separate selector. Positions are zero-based.

| Source | Selector |
| --- | --- |
| KG statement | `{"unit":"statement"}`; the source ID already identifies the complete statement |
| Table row | `{"unit":"table_row","row_index":2}` |
| Whole table | `{"unit":"whole_table"}` |
| Infobox key–value pair | `{"unit":"infobox_field","field":"Language","field_occurrence":0}`; optional `row_index` must agree |
| Image-caption row | `{"unit":"infobox_row","row_index":0}`, indexed in stored `rows` |

Use a whole-table citation only when the model saw the complete table. Retain that context in the trace. Citations outside the question’s Golden Evidence appear in `unconfirmed_citation_keys`. AE-Match can accept them when their content supports the answer. A whole table and a specific row have different selectors, as do an infobox key–value pair and an image caption.

## Quality metrics

For each question, follow its `evidence_refs` through `gold_units[].ref` to the annotated source ID and selector. [segments.py](segments.py) expands whole-table annotations to all eligible data rows and unions the selected segments into the gold set $G$. Multiple references to the same segment count once. Collection membership alone cannot establish relevance.

Apply the same eligibility rules to gold and retrieval. Keep each KG statement, each table row with at least one nonblank cell `text`, and each `normal` infobox row with both nonblank `field` and `value`. Ignore known ineligible units such as empty rows, headings and image captions. For the ranked list $R$, keep each eligible ID at its first occurrence without backfilling from later retrieval candidates. Apply the rank cutoff **after** filtering and deduplication.

For example, suppose only row 2 of table T is relevant. Returning rows 0, 0 and 2 gives two distinct segments. At K = 1, all four retrieval scores are zero. At K = 2, Precision@2 is 1/2, Recall@2 and Hit@2 are 1, and MRR@2 is 1/2. Retrieving only row 0 earns no credit, even if the generator reads all of T.

Compute each metric per question and report its macro-average over submitted IDs as a percentage. An empty ranking scores zero on all four retrieval metrics.

| Metric | Per-question definition |
| --- | --- |
| Precision@K | Number of relevant segments in the first K ranks of $R$ divided by K. Missing ranks count as nonrelevant. |
| Recall@K | Number of relevant segments in the first K ranks of $R$ divided by the size of $G$, or zero if $G$ is empty |
| Hit@K | 1 if a relevant segment appears within the first K ranks, otherwise 0 |
| MRR@K | Reciprocal of the first relevant rank (starting at 1) within the first K ranks, otherwise 0 |
| Answer Set EM | 1 if normalized predicted and confirmed answer sets are equal, otherwise 0 |
| AE-Match | 1 if Answer Set EM is 1 and the judge finds that the citations support every answer, otherwise 0 |

The annotations do not specify which combinations of segments are sufficient, so the evaluator does not report Sufficiency or Grounded EM. See the [baseline results](../results/README.md) for the mapping from native retrieval units to ranked segments.

### Strict Answer Set EM normalization

Normalization applies Unicode NFC, casefold, whitespace collapse, and trimming to each answer text. All punctuation and symbols are preserved. Compare sets: answer order and duplicate normalized texts do not matter, and normalized-empty items are ignored.

There is no alias lookup, ID matching, numeric/date parsing, or unit conversion. Punctuation differences remain literal: `1.5` differs from `15`, `-1` from `1`, and `10²` from `102`. `93 minutes` and `5580 seconds` also differ.

### Answer and Evidence Match (AE-Match)

AE-Match requires an exact answer set **and** sufficient cited evidence. A mismatch, missing citations or a failed prediction scores zero without a judge call. For an exact match with citations, Qwen3.8-27B checks whether the cited content supports every answer and every necessary intermediate fact under the question’s constraints. Every citation must contribute. Alternative evidence outside the annotated set is allowed. The judge does not see the confirmed answers.

The denominator is the same as for Answer Set EM. For example, Naive RAG matches 176 of the 228 dev/test answer sets. Of these, 158 pass the evidence check, so AE-Match is 158/228 (69.30%). For methods that cannot identify their supporting evidence, such as the two FiD baselines, omit `--ae-match` and report the metric as unavailable.

See the [scoring procedure](ae_match/README.md) and [judge prompt](ae_match/prompt.txt) for evidence rendering, model checks, output labels and retries.

## Recover segment rankings from archived runs

New baseline runs already write `retrieved_segment_ids`. For an archive with predictions and the underlying retrieval outputs, activate the `Hero` environment and run the matching command from the repository root. Complete source IDs alone cannot recover the ranking. Choose a fresh output file.

```bash
python evaluation/export_segments.py --method bm25 --run-dir "$bm25_run" --output bm25-segments.jsonl
python evaluation/export_segments.py --method unihgkr --run-dir "$unihgkr_run" --output unihgkr-segments.jsonl
python evaluation/export_segments.py --method naive_rag --run-dir "$rag_run" \
  --chunk-map "$index_dir/chunk_map.jsonl" --output rag-segments.jsonl
```

The script joins predictions by question ID with BM25 `details.jsonl`, UniHGKR `retrieval.jsonl` or Naive RAG `trace.jsonl`. It preserves answers, citations and status. For the paper’s Naive RAG configuration only, `--rebuild-bge-large` can replace `--chunk-map` when the original map is missing. This offline reconstruction uses the installed corpus (`--data-dir`, default `Data`) and the cached BGE-large tokenizer at revision `d4aa6901d3a41ba39fb536a557fa166f842b0e09`. It checks every retrieved chunk ID and source. Reconstructed boundaries cannot be independently confirmed without the original map. Pass the resulting JSONL to `--predictions` with a new output directory.

## Evaluate the paper’s 228-question subset

Keep the complete dataset installed. Submit predictions for the same 82 dev and 146 test IDs for each method. Include explicit failure rows so every method has the same denominator. A 228-row prediction file can be scored directly with the standard command above. For a full run, first select the predictions by ID. Run this from the repository root with `run_dir` set to the baseline directory:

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

For Naive RAG, append `--ae-match` to the scoring command. Leave it off for both FiD methods. To include efficiency, use a fresh run directory with the selected predictions named `predictions.jsonl`, the original `trace.jsonl` and `run_manifest.json`, then evaluate with `--run-dir`.

## Outputs and self-checks

- `summary.json` includes `retrieval_granularity` (`data_segment`), six quality columns, the denominator (`questions`, equal to `received_questions`), lookup-set size (`reference_questions`), `unsuccessful_questions`, `ae_match_status`, and `pending_ae_match_questions`.
- `per_question.jsonl` gives one result per prediction in input order, including `retrieved_segments` and `gold_segments` counts, normalized answer counts, and unconfirmed citation keys.
- `run_manifest.json`: input/data/evaluator bindings and `ae_match_context` when judging runs.
- `validation_errors.json`: rejected submission locations/reasons; no official score is produced.

When enabled, the evaluator stores decisions in `ae_match_cache.json` and any format retries in `ae_match_retry_cache.json` inside the metrics directory. A disabled AE-Match is `null` with status `not_evaluated`. A requested but unresolved check leaves the aggregate `null` with overall status `pending_ae_match`. The CLI exits with code 0 on completion, 2 on input or configuration errors, and 3 on pending judgments.

Run the local self-checks without model inference:

```bash
conda run --no-capture-output -n Hero python -B evaluation/check_data.py
conda run --no-capture-output -n Hero python -B evaluation/check_segments.py
conda run --no-capture-output -n Hero python -B evaluation/check_metrics.py
conda run --no-capture-output -n Hero python -B evaluation/ae_match/check.py
conda run --no-capture-output -n Hero python -B evaluation/check_integration.py
```

## Efficiency

Efficiency reports three families: `LLM Tokens per Question` (mean input and output counts separately), `LLM Calls per Question`, and `LLM Generation Time per Question`. Its denominator, `generation_completed_questions`, counts questions with at least one completed model-generation attempt, including those whose subsequent answer parsing or citation validation fails. `successful_questions` and `failed_questions` separately describe final prediction status. With no completed model generations, all efficiency means are `null`. Only traces matching submitted question IDs are included. Quality metrics use every submitted question, including failures.

For each question, sum only generation attempts with status `completed`: their actual input and output tokens, calls, and generation durations. Three attempts with two completed attempts contribute two calls and only those two attempts' tokens/time. Count prompt examples and chat wrapping in input; cached input is part of input and reasoning is part of output, neither added twice. Retain reasoning counts only, never thought text or reconstructable token IDs.

For the local Naive RAG and BM25 + FiD baselines, `generation_seconds` is the sum of model computation and conversion of output token IDs to text. Retrieval, context construction, prompt construction and tokenization, model startup, and final answer postprocessing are outside this interval. The local backend records both component times. For an API backend, generation duration measures the adapter call and includes transport and provider wait. Failed-call time and retry sleeps do not contribute to the efficiency summary.

Run traces retain all QA attempts, including failed/retried attempts' statuses, token usage, and generation durations; filtering changes the summary only. Unknown failed-attempt usage does not block completed-attempt token means. Missing traces or unknown usage/duration for retained completed attempts make the affected mean `null`; never replace unknowns with zero.

Naive RAG's attempt journal supports identical-configuration resume and skips committed terminal questions. Invalid JSON, truncation, or invalid/invisible citations fail without repair calls or annotation-guided retries. See the [baseline runtime](../baseline/naive_rag/README.md) for request deadlines, retry rules, and resume commands. AE-Match has a separate 60-second deadline per attempt and retries retryable failures at most three times, waiting 5 seconds between attempts.
