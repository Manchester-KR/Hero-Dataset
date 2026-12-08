"""Run the BM25 + FiD baseline and write Hero evaluator-compatible JSONL."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from answers import answer_for_hero
from retrieval import BM25Retriever


PROJECT = Path(__file__).resolve().parents[2]
OUTPUTS = PROJECT / 'outputs' / 'bm25'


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
                        default=PROJECT / 'outputs/serialized/navreg-fixed-serialization-v3/records.jsonl')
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
    (run_dir / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')

    with (run_dir / 'predictions.jsonl').open('x', encoding='utf-8') as predictions, \
         (run_dir / 'details.jsonl').open('x', encoding='utf-8') as details:
        for question_id, question in questions.items():
            start = perf_counter()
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
            if reader is not None:
                generated, info = reader.generate(question, evidences)
                answer, selection = answer_for_hero(question, generated, retriever.units(evidences))
                if answer:
                    prediction['answers'] = [answer]
                detail.update(info, generated_answer=generated, answer_selection=selection)
            detail['elapsed_seconds'] = perf_counter() - start
            write_jsonl(predictions, prediction)
            write_jsonl(details, detail)
    print(f'Predictions saved to {run_dir / "predictions.jsonl"}', flush=True)


if __name__ == '__main__':
    main()
