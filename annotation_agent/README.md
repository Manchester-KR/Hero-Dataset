# HERO-QA annotation agent

This folder shows how we propose answers and supporting evidence for human review. It includes the English [prompt](annotation_prompt_en.txt) and [output schema](annotation_output.schema.json) used in the question-only annotation run. The Python implementation adapts the original runner to ordinary JSONL files.

## How a question becomes a proposal

1. **Isolate the input.** The runner inserts only `question_id`, `question` and `domain` into the prompt. Original answers, entity hints, split labels and evidence references stay out of the prompt.
2. **Plan the checks.** The model identifies the requested relation, unknowns, conditions and intermediate facts. It can revise its plan after a lookup. The prompt guides these decisions. The Python code does not impose a fixed sequence of queries.
3. **Collect evidence.** The model repeatedly calls three read-only tools over MCP. `search_corpus` finds candidates across knowledge graphs, tables and infoboxes using SQLite FTS5, BM25 ranking and optional entity IDs. `get_record` shows source context and reference IDs. `read_evidence` resolves an exact reference before citation. The model checks for additional answers, alternative support and conflicts.
4. **Explain support.** Each answer points to one or more proof branches. All steps in a branch must hold. Within a step, `or_options: [["A","B"],["C"]]` means A and B together suffice, or C alone suffices. Evidence can support an intermediate fact. The model reports findings for each source type.
5. **Validate and review.** Python checks the output structure, search coverage, answer indices and citations. It rereads cited content and compares it with the tool log. A successful check establishes reference integrity. Human reviewers still assess meaning, coverage and answer correctness.

| Proposed decision | Meaning |
| --- | --- |
| `retain` | The agent found complete support with no unresolved conflict. |
| `review` | A necessary fact or coverage check remains unresolved. |
| `discard` | Applicable evidence conflicts under the same conditions and cannot be reconciled. |

A failed invocation is recorded separately as `execution_failed`. A search miss alone never establishes a conflict.

## Offline walkthrough

Use Python 3.11+ on Linux with SQLite FTS5. Run from this folder. These commands require no model, credentials or downloads.

```bash
python3 demo.py
python3 -m unittest -q
python3 corpus.py build
python3 corpus.py search --query "Copper Orchard"
python3 corpus.py read 'table:1#row=0'
python3 run_annotation.py --questions examples/questions.jsonl --out runs/demo --prepare-only
```

[demo.py](demo.py) sends real tool requests to [corpus_mcp.py](corpus_mcp.py) over stdio. It checks a [handwritten proposal](examples/proposal.json) against the fictional records in [examples/corpus](examples/corpus). Each of three alternatives independently credits Alex Vale. Expect three successful readbacks and pending human review. Preparation saves the projected inputs, configuration, prompt and schema without inference.

## Optional model run

The historical configuration used Codex CLI with `gpt-6.1-sol` and `ultra`. Live use needs an authenticated CLI compatible with the flags in [run_annotation.py](run_annotation.py), MCP and structured output. Model availability depends on your environment. Override `ANNOTATION_MODEL` and `ANNOTATION_EFFORT` as needed. This step sends question text and retrieved content to the model provider and can incur charges.

```bash
python3 corpus.py build
python3 run_annotation.py --questions examples/questions.jsonl --out runs/live --workers 1
```

The runner starts an isolated read-only session per attempt with web search disabled. It retries execution or validation failures up to three times after the first attempt. Repeat the command to resume pending questions. Use a fresh run directory after changing inputs, code, model configuration or data. Keep `runs/` and `.cache/` private. They can contain prompts, retrieved content, local paths and execution logs.

## Using the released corpus

For a new experiment, point `ANNOTATION_CORPUS` at the directory containing `kg.jsonl`, `tables.jsonl` and `infoboxes.jsonl` from [Hero Dataset v1.1.0](https://zenodo.org/records/25135970). Set it before building the index and keep it set for the run. [corpus.py](corpus.py) builds a local index from these files. Use a new corpus directory when changing snapshots. Supply a JSON array or JSONL file of questions with unique numeric string IDs and nonempty question and domain strings.

The original annotation searched the Base Corpus $D_0$. The published Data Corpus $D$ is a selected subset. Search results can differ. The adapter uses local navigation references such as `#target=0`, `#row=0` and `#field=Language&occurrence=0`. These require mapping before use in the public evaluation format. The release also supports image-caption annotations outside this runner’s field selectors.

## Human handoff

Open `runs/<run>/completed/<id>.json` and inspect the question, answer set, proof steps and hydrated evidence. For each step, check the entity, qualifiers, row headers or infobox section. Mark each evidence link as supporting or unsupported in that specific context. Check for missing answers and resolve disputed cases before accepting Golden Evidence. The private review interface, historical traces, data exports and distractor selection pipeline are outside this example.

## Evidence screening with Codex

Each invocation searches exactly one corpus directory. Supply kg.jsonl,
tables.jsonl and infoboxes.jsonl in that directory. These are source formats
within one corpus. Prepare any combined corpus externally before invoking
the screener. Repeating --corpus is an error. Use separate output directories
and indexes for separate scopes.

From annotation_agent, export each desired scope independently from the
downloaded HERO release. Skip the export for a ready-to-use corpus.

```sh
python export_scope.py --scope D1 --out runs/input-D1
python export_scope.py --scope DE --out runs/input-DE
python run_screening.py --corpus runs/input-D1 --questions ../Data/qa_pairs.jsonl --out runs/check-D1
python run_screening.py --corpus runs/input-DE --questions ../Data/qa_pairs.jsonl --gold runs/input-DE/gold.json --out runs/check-DE
```

Use --prepare-only for offline indexing. Repeat without that flag to run.
The authenticated Codex CLI uses the same model, effort, tool restrictions
and retry policy as the original annotation agent. Each attempt has 1800
seconds. Resume with unchanged inputs and the same output path.
QA JSONL requires a numeric string question_id, question and answers
(objects with label). Only the question and confirmed answer labels enter
the QA prompt. The search tools read only the three supplied source files.
Use --gold for addition review. It supplies known selector keys per question
in the export format, compared after inference. Omit it for source exclusion.
The agent searches each source type, navigates records and reads exact
references. Direct answers, joint contributions and useful intermediate facts
are eligible without a complete proof. Search can miss relevant segments.

- `gold_review.json` lists only additional candidate links in Golden Evidence Data.
  Existing annotations are trusted per question. A whole-table reference covers
  every row of that table for that question. A row reference covers only that
  row. Repeated infobox fields are distinguished by occurrence. A source used
  for another question may provide a new link. Only human-confirmed additions
  should be incorporated into the next release.
- `flagged_sources.json` groups distractor findings by complete source across
  questions. A supported segment flags its entire source for exclusion. Uncertain
  findings alone request review. Original corpus and annotations stay intact.
- `summary.json` records coverage and incomplete questions. Only use a completed
  run for release decisions. The agent does not certify absence of evidence.
