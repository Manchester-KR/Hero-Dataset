# Answer and Evidence Match (AE-Match)

AE-Match gives one point for a correct answer set supported by the system’s own citations.

Run from the repository root with the [local Qwen model and worker](../../baseline/naive_rag/README.md) and the usual evaluation inputs.

```bash
bash scripts/evaluate.sh \
  --predictions /path/to/predictions.jsonl \
  --output-dir outputs/runs/my-evaluation/metrics \
  --ae-match --ae-match-config configs/runtime.yml
```

The switch works with `--run-dir` and `--k` too. The retrieval cutoff does not change which citations are judged.

## Scoring

1. Use the existing Answer Set EM. It compares normalized sets, ignoring order, duplicates, letter case and excess whitespace. Missing, extra or nonmatching answers receive zero without a model call.
2. An exact prediction without citations receives zero. For an exact prediction with citations, render only the selected evidence with its source context. The [prompt](ae_match_judge_prompt.txt) asks whether the citations jointly establish every answer under the question's constraints and whether each citation contributes. Relevant alternative evidence and equivalent wording are valid. The judge never receives gold answers, gold evidence IDs, retrieval rankings, or prior judgments.
3. Score one only for an exact match and a `true` judgment. Report 100 times the sum of scores divided by **all submitted questions**, including explicit failures and EM mismatches. If a method cannot return citations, report the metric as unavailable in baseline comparisons. Do not substitute retrieved passages for citations.

A KG citation includes the statement and its qualifiers. A table row includes the headers and table context. A whole-table selector includes all rows. An infobox citation includes the selected field or caption with its page and headings. The judge receives the question ID, question, predicted answer texts and rendered citations.

The judge runs locally in non-thinking mode with seed 0 and a maximum of 16 output tokens. It uses the [Naive RAG sampling profile](../../baseline/naive_rag/configs/method.yml). It requires the pinned Qwen3.8-27B GGUF UD-Q4_K_M weights and tokenizer. The evaluator checks SHA-256 hashes of the model, tokenizer and chat template before inference.

## Outputs and recovery

- `per_question.jsonl` contains the binary `AE-Match` field and an `evidence_support` decision of `true`, `false`, `skipped_em`, `no_citations` or `pending`.
- `summary.json` includes the percentage under `metrics["AE-Match"]`. An unresolved judgment leaves the aggregate null and exits with code 3. Rerun the same command to resume.
- `ae_match_cache.json` stores decisions keyed by the exact judge input and configuration. A change in model configuration, data version or prompt requires a fresh output directory.
- If the first request returns no valid label, the evaluator retries once with a format reminder appended to the system message. The reminder reads “Return only one word in lowercase. Do not explain.” The request key identifies the original input. The separate `ae_match_retry_cache.json` records the actual retry prompt and decisions. A valid first decision is never retried. The field `support_format_retry` identifies labels from this second pass.
- `run_manifest.json` records the judge settings and prompt. Keep machine-specific paths and caches out of publications.

Run `python -B evaluation/ae_match/check.py` for local tests without a model.
