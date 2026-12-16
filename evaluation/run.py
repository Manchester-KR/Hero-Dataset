"""Score predictions locally with optional AE-Match evaluation."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from score import (DEFAULT_DATA, DEFAULT_K, add_rank_argument, load_assets, read_jsonl, validate_submissions,
                   evaluate, write_json, write_jsonl)
from summarize import summarize


async def evaluate_predictions(predictions, output_dir, data_dir=DEFAULT_DATA, run_dir=None,
                               ae_match=False, ae_match_runtime=None, k=DEFAULT_K):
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
    submissions, errors = validate_submissions(read_jsonl(predictions), assets)
    if errors:
        write_json(output_dir / 'validation_errors.json', errors)
        raise ValueError('invalid prediction file; see validation_errors.json')
    (output_dir / 'validation_errors.json').unlink(missing_ok=True)
    if run_dir is not None:
        run_dir = Path(run_dir)
        efficiency = summarize(read_jsonl(run_dir / "trace.jsonl"), submissions)
        write_json(run_dir / "efficiency.json", efficiency)
    summary, results = evaluate(submissions, assets, k)
    if ae_match:
        from ae_match import METRIC, evaluate_ae_match
        value, pending, context = await evaluate_ae_match(submissions, assets, results, output_dir, ae_match_runtime)
        summary['metrics'][METRIC] = value
        summary['pending_ae_match_questions'] = pending
        summary['ae_match_status'] = 'pending' if pending else 'scored'
        if pending:
            summary['status'] = 'pending_ae_match'
        binding['ae_match_context'] = context
    write_json(output_dir / 'summary.json', summary)
    write_jsonl(output_dir / 'per_question.jsonl', results)
    write_json(evaluation_manifest, binding)
    return summary


async def evaluate_run(run_dir, ae_match=False, ae_match_runtime=None, k=DEFAULT_K):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'run_manifest.json').read_text())
    directory = 'metrics' if k == DEFAULT_K else f'metrics_k{k}'
    return await evaluate_predictions(run_dir / 'predictions.jsonl', run_dir / directory,
                                      manifest['config']['paths']['data_root'], run_dir=run_dir,
                                      ae_match=ae_match, ae_match_runtime=ae_match_runtime, k=k)


async def main_async():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--ae-match', action='store_true',
                        help='Require Answer Set EM and support from cited evidence using the local Qwen judge')
    parser.add_argument('--ae-match-config', type=Path, help='Local Qwen runtime YAML')
    add_rank_argument(parser)
    args = parser.parse_args()
    if args.k < 1:
        parser.error('rank cutoff K must be a positive integer')
    options = {'k': args.k, 'ae_match': args.ae_match, 'ae_match_runtime': args.ae_match_config}
    if args.run_dir:
        result = await evaluate_run(args.run_dir, **options)
    else:
        if not args.predictions or not args.output_dir:
            parser.error('provide --run-dir, or both --predictions and --output-dir')
        result = await evaluate_predictions(args.predictions, args.output_dir, args.data_dir, **options)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 3 if result['status'] == 'pending_ae_match' else 0


if __name__ == '__main__':
    try:
        raise SystemExit(asyncio.run(main_async()))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print('Cannot evaluate: ' + str(exc), file=sys.stderr)
        raise SystemExit(2)
