"""Average completed generation consumption over questions with completed attempts."""
import argparse
import json
import math
from pathlib import Path


def summarize(traces, expected_ids):
    expected_ids = list(expected_ids)
    if not expected_ids or any(not isinstance(qid, str) or not qid for qid in expected_ids):
        raise ValueError("expected nonempty prediction question IDs")
    selected = set(expected_ids)
    if len(selected) != len(expected_ids):
        raise ValueError("duplicate prediction question ID")
    rows = {row["question_id"]: row for row in traces if row["question_id"] in selected}
    sums = {'input_tokens': 0, 'output_tokens': 0, 'calls': 0, 'seconds': 0.0}
    coverage = dict.fromkeys(sums, 0)
    successful = failed = generation_completed = missing = unknown = 0

    def token_count(value):
        return type(value) is int and value >= 0

    for qid in expected_ids:
        row = rows.get(qid)
        if row is None:
            missing += 1
            continue
        if row.get('status') in ('failed', 'timeout', 'refused'):
            failed += 1
        elif row.get('status') == 'completed':
            successful += 1
        else:
            unknown += 1
            continue
        attempts = row.get('llm_attempts')
        complete = (row.get('attempts_complete') is True and isinstance(attempts, list)
                    and all(isinstance(attempt, dict) for attempt in attempts))
        attempts = [attempt for attempt in attempts if isinstance(attempt, dict) and attempt.get('status') == 'completed'] if isinstance(attempts, list) else []
        if not attempts:
            continue
        generation_completed += 1
        calls = [attempt.get('candidate_count', 1) for attempt in attempts]
        known_calls = [value for value in calls if token_count(value) and value > 0]
        sums['calls'] += sum(known_calls)
        if complete and len(known_calls) == len(calls):
            coverage['calls'] += 1
        for key in ('input_tokens', 'output_tokens'):
            values = [attempt.get(key) for attempt in attempts]
            known = [value for value in values if token_count(value)]
            sums[key] += sum(known)
            if complete and len(known) == len(values):
                coverage[key] += 1
        seconds = [attempt.get('generation_seconds') for attempt in attempts]
        known_seconds = [value for value in seconds if type(value) in (int, float)
                         and value >= 0 and math.isfinite(value)]
        sums['seconds'] += sum(known_seconds)
        if complete and len(known_seconds) == len(seconds):
            coverage['seconds'] += 1

    def mean(key):
        return sums[key] / generation_completed if generation_completed and not missing and not unknown and coverage[key] == generation_completed else None

    return {'efficiency_version': 'hero-successful-generation-efficiency-v6',
            "scope": "submitted_question_ids",
            'reporting_scope': 'completed_generation_attempts_over_generation_completed_questions',
            'questions': len(expected_ids), 'total_questions': len(expected_ids), 'trace_questions': len(rows),
            'successful_questions': successful, 'failed_questions': failed,
            'generation_completed_questions': generation_completed,
            'missing_trace_questions': missing, 'unknown_status_questions': unknown,
            'metrics': {'LLM Tokens per Question': {key: mean(key) for key in ('input_tokens', 'output_tokens')},
                        'LLM Calls per Question': mean('calls'), 'LLM Generation Time per Question': mean('seconds')},
            'latency_unit': 'seconds', 'known_subtotals': sums, 'complete_question_coverage': coverage,
            'retry_wait_excluded': True, 'failed_attempts_excluded': True, 'judge_excluded': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    with (args.run_dir / "predictions.jsonl").open(encoding="utf-8") as stream:
        ids = [json.loads(line)["question_id"] for line in stream if line.strip()]
    traces = [json.loads(line) for line in (args.run_dir / 'trace.jsonl').read_text().splitlines() if line.strip()]
    result = summarize(traces, ids)
    (args.run_dir / 'efficiency.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
