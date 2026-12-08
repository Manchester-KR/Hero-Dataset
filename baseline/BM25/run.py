"""Run the BM25 + FiD baseline and write Hero evaluator-compatible JSONL."""

import argparse
import json
from pathlib import Path
import sys

from answers import answer_for_hero
from retrieval import BM25Retriever


PROJECT = Path(__file__).resolve().parents[2]
OUTPUTS = PROJECT / 'outputs' / 'bm25'
sys.path.insert(0, str(PROJECT / 'evaluation'))
from score import read_jsonl, write_json
from summarize import summarize


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k', type=positive_int, default=100, help='BM25 evidence limit before deduplication')
    parser.add_argument('--max-input-tokens', type=positive_int, default=200, help='T5 tokens per formatted evidence')
    parser.add_argument('--records', type=Path,
                        default=PROJECT / 'outputs/serialized/naive-rag-fixed-serialization-v3/records.jsonl')
    parser.add_argument('--questions', type=Path, default=PROJECT / 'Data' / 'qa_pairs.jsonl')
    parser.add_argument('--checkpoint', type=Path, default=OUTPUTS / 'models' / 'convinse-fid')
    parser.add_argument('--tokenizer', default='t5-base')
    parser.add_argument('--run-dir', type=Path, help='new output directory, defaults to outputs/bm25/k{K}')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--encoder-batch-size', type=positive_int, default=16,
                        help='passages per encoder forward call')
    parser.add_argument('--question-id', action='append', help='process only the given ID, can be repeated')
    parser.add_argument('--retrieval-only', action='store_true', help='write retrieval and diagnostics without loading FiD')
    return parser.parse_args()


def load_questions(path, selected_ids):
    selected = set(selected_ids or [])
    questions = {}
    with path.open(encoding='utf-8') as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row['question_id']
            if not selected or qid in selected:
                if qid in questions:
                    raise ValueError(f'Duplicate question ID: {qid}')
                questions[qid] = row['question']
    if selected.difference(questions):
        raise ValueError(f'Unknown question IDs: {sorted(selected.difference(questions))}')
    if not questions:
        raise ValueError(f'No questions in {path}')
    return questions


def write_jsonl(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    stream.flush()


def main():
    args = arguments()
    questions = load_questions(args.questions, args.question_id)
    run_dir = args.run_dir or OUTPUTS / f'k{args.k}'
    if run_dir.exists():
        raise FileExistsError(f'Choose a new run directory: {run_dir}')
    reader = None
    if not args.retrieval_only:
        from reader import FiDReader
        reader = FiDReader(args.checkpoint, args.tokenizer, args.device, args.max_input_tokens, args.encoder_batch_size)
    retriever = BM25Retriever(args.records)
    print(f'Indexed {len(retriever.evidences):,} evidence units. Running K={args.k} on {len(questions):,} questions.', flush=True)
    run_dir.mkdir(parents=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(run_dir / 'settings.json', settings)
    manifest = {'run_version': 'bm25-fid-run-v1',
                'config': {'method': 'BM25 + FiD', 'settings': settings,
                           'paths': {'data_root': str(args.questions.resolve().parent)}},
                'question_order': list(questions), 'expected_questions': len(questions),
                'scope': 'formal' if len(questions) == 500 else 'debug'}
    write_json(run_dir / 'run_manifest.json', manifest)

    with (run_dir / 'predictions.jsonl').open('x', encoding='utf-8') as predictions, \
         (run_dir / 'details.jsonl').open('x', encoding='utf-8') as details, \
         (run_dir / 'trace.jsonl').open('x', encoding='utf-8') as traces:
        for question_id, question in questions.items():
            hits = retriever.retrieve(question, args.k)
            evidences = [evidence for evidence, _ in hits]
            record_ids = list(dict.fromkeys(evidence.record_id for evidence in evidences))
            prediction = {'question_id': question_id, 'retrieved_record_ids': record_ids[:100],
                          'status': 'completed', 'answers': [], 'citations': []}
            detail = {'question_id': question_id, 'k': args.k,
                      'retrieved_count': min(args.k, len(retriever.evidences)),
                      'deduplicated_count': len(evidences),
                      'evidence_scores': [{'unit_id': evidence.unit_id, 'record_id': evidence.record_id, 'score': score}
                                          for evidence, score in hits]}
            attempts = []
            if reader is not None:
                generated, info = reader.generate(question, evidences)
                attempts.append({'status': 'completed', 'candidate_count': info['calls'],
                                 **{key: info[key] for key in ('input_tokens', 'output_tokens', 'total_tokens',
                                                             'generation_seconds')}})
                answer, selection = answer_for_hero(question, generated, retriever.units(evidences))
                if answer:
                    prediction['answers'] = [answer]
                detail.update(info, generated_answer=generated, answer_selection=selection)
            write_jsonl(predictions, prediction)
            write_jsonl(details, detail)
            write_jsonl(traces, {'trace_version': 'bm25-fid-trace-v1', 'question_id': question_id,
                                'status': prediction['status'], 'attempts_complete': True,
                                'llm_attempts': attempts})
    efficiency = summarize(read_jsonl(run_dir / 'trace.jsonl'), manifest['question_order'])
    efficiency['scope'] = manifest['scope']
    write_json(run_dir / 'efficiency.json', efficiency)
    print(f'Predictions saved to {run_dir / "predictions.jsonl"}', flush=True)


if __name__ == '__main__':
    main()
