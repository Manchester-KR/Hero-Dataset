"""Score predictions locally; only Answer LLM can invoke a model."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from score import (DEFAULT_DATA, DEFAULT_K, add_rank_argument, load_assets, read_jsonl, validate_submissions,
                   evaluate, write_json, write_jsonl)
from summarize import summarize


async def evaluate_predictions(predictions, output_dir, data_dir=DEFAULT_DATA, run_dir=None,
                               answer_llm=False, answer_llm_runtime=None, answer_llm_backend='local', k=DEFAULT_K):
    output_dir = Path(output_dir)
    assets = load_assets(data_dir)
    binding = {**assets['context'], 'rank_cutoff': k, 'predictions': str(Path(predictions).resolve())}
    evaluation_manifest = output_dir / 'run_manifest.json'
    if output_dir.exists() and any(output_dir.iterdir()):
        try:
            previous = json.loads(evaluation_manifest.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError('output directory is nonempty and has no valid evaluation manifest; choose a new directory') from exc
        if not isinstance(previous, dict) or any(previous.get(key) != value for key, value in binding.items()):
            raise ValueError('output directory belongs to different predictions, data, evaluator, or rank cutoff; choose a new directory')
    output_dir.mkdir(parents=True, exist_ok=True)
    if not evaluation_manifest.exists():
        write_json(evaluation_manifest, binding)
    manifest = None
    if run_dir is not None:
        run_dir = Path(run_dir)
        manifest = json.loads((run_dir / 'run_manifest.json').read_text())
        efficiency = summarize(read_jsonl(run_dir / 'trace.jsonl'), manifest['question_order'])
        efficiency['scope'] = manifest['scope']
        write_json(run_dir / 'efficiency.json', efficiency)
    submissions, errors = validate_submissions(read_jsonl(predictions), assets)
    if errors:
        write_json(output_dir / 'validation_errors.json', errors)
        raise ValueError('invalid prediction file; see validation_errors.json')
    (output_dir / 'validation_errors.json').unlink(missing_ok=True)
    summary, results = evaluate(submissions, assets, k)
    from answer_llm import evaluate_answer_llm
    llm = await evaluate_answer_llm(submissions, assets, output_dir, runtime_path=answer_llm_runtime,
                                    cache_path=output_dir.parent / 'answer_llm_cache.json',
                                    execute=answer_llm, backend=answer_llm_backend)
    summary['metrics']['Answer LLM'] = llm['metric']
    summary['pending_answer_llm_questions'] = llm['pending_questions']
    summary['answer_llm_status'] = ('scored' if not llm['pending_questions'] else
                                    'pending' if answer_llm else 'not_evaluated')
    if answer_llm and llm['pending_questions']:
        summary['status'] = 'pending_answer_llm'
    for row in results:
        decision = llm['per_question'][row['question_id']]
        row.update({'Answer LLM': decision['score'], 'answer_llm_decision': decision['decision']})
    if manifest is not None:
        summary['scope'] = manifest['scope']
    write_json(output_dir / 'summary.json', summary)
    write_jsonl(output_dir / 'per_question.jsonl', results)
    write_json(evaluation_manifest, {**binding, 'answer_llm_context': llm['context']})
    return summary


async def evaluate_run(run_dir, answer_llm=False, answer_llm_runtime=None, answer_llm_backend='local', k=DEFAULT_K):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'run_manifest.json').read_text())
    if len(manifest['question_order']) < 500:
        efficiency = summarize(read_jsonl(run_dir / 'trace.jsonl'), manifest['question_order'])
        efficiency['scope'] = 'debug'
        write_json(run_dir / 'efficiency.json', efficiency)
        return {'status': 'debug_only', 'questions': len(manifest['question_order']), 'quality': 'full-500 scoring skipped'}
    directory = 'metrics' if k == DEFAULT_K else f'metrics_k{k}'
    return await evaluate_predictions(run_dir / 'predictions.jsonl', run_dir / directory,
                                      manifest['config']['paths']['data_root'], run_dir=run_dir,
                                      answer_llm=answer_llm, answer_llm_runtime=answer_llm_runtime,
                                      answer_llm_backend=answer_llm_backend, k=k)


async def main_async():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--answer-llm', action='store_true', help='Judge complete answers and their cited evidence jointly')
    parser.add_argument('--answer-llm-backend', choices=['local', 'api'], default='local')
    parser.add_argument('--answer-llm-config', type=Path, help='Local runtime YAML, or API judge JSON when backend=api')
    add_rank_argument(parser)
    args = parser.parse_args()
    if args.k < 1:
        parser.error('rank cutoff K must be a positive integer')
    if args.answer_llm_backend == 'api' and args.answer_llm_config is None:
        parser.error('--answer-llm-config is required for the API judge')
    options = {'k': args.k, 'answer_llm': args.answer_llm, 'answer_llm_runtime': args.answer_llm_config,
               'answer_llm_backend': args.answer_llm_backend}
    if args.run_dir:
        result = await evaluate_run(args.run_dir, **options)
    else:
        if not args.predictions or not args.output_dir:
            parser.error('provide --run-dir, or both --predictions and --output-dir')
        result = await evaluate_predictions(args.predictions, args.output_dir, args.data_dir, **options)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 3 if result['status'] == 'pending_answer_llm' else 0


if __name__ == '__main__':
    try:
        raise SystemExit(asyncio.run(main_async()))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print('Cannot evaluate: ' + str(exc), file=sys.stderr)
        raise SystemExit(2)
