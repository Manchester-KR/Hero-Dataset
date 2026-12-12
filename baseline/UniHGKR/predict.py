"""Run the CONVINSE reader on a finished UniHGKR dev/test retrieval."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from baseline.BM25.answers import answer_for_hero
from baseline.BM25.reader import FiDReader
from baseline.BM25.retrieval import Evidence
from .retrieve import K, QA, ROOT, questions


def units(stream, evidence):
    documents = {}
    for item in evidence:
        if item.offset not in documents:
            stream.seek(item.offset)
            documents[item.offset] = json.loads(stream.readline())
        document = documents[item.offset]
        unit = document['units'][item.unit_index]
        if unit['unit_id'] != item.unit_id or document['source_record_id'] != item.record_id:
            raise ValueError('Evidence identity mismatch')
        yield document['source_type'], unit['metadata'], item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/bm25/models/convinse-fid')
    parser.add_argument('--tokenizer', default='t5-base')
    args = parser.parse_args()
    run = args.run_dir
    selected = questions()
    settings = json.loads((run / 'settings.json').read_text())
    records = Path(settings['records'])
    with records.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != settings['records_sha256'] or hashlib.sha256(QA.read_bytes()).hexdigest() != settings['qa_sha256']:
        raise ValueError('Input files changed after retrieval')
    rows = [json.loads(line) for line in (run / 'retrieval.jsonl').read_text().splitlines()]
    if [r['question_id'] for r in rows] != list(selected) or any(len(r['hits']) != K for r in rows):
        raise ValueError('Expected one complete retrieval per dev/test question')
    settings.update(checkpoint=str(args.checkpoint.resolve()), tokenizer=args.tokenizer,
                    max_input_tokens=200, encoder_batch_size=16, decoder_max_length=50)
    manifest = dict(scope='dev+test', question_order=list(selected), expected_questions=len(selected),
                    config=dict(method='UniHGKR-base + FiD', settings=settings,
                                paths={'data_root': str(QA.parent)}))
    reader = FiDReader(args.checkpoint, args.tokenizer, 'cuda', 200, 16)
    with ExitStack() as stack:
        stream = stack.enter_context(records.open('rb'))
        files = {name: stack.enter_context((run / (name + '.jsonl')).open('x'))
                 for name in ('predictions', 'trace', 'details')}
        (run / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
        for number, row in enumerate(rows, 1):
            qid = row['question_id']
            question, _, split = selected[qid]
            evidence = [Evidence(**hit['evidence']) for hit in row['hits']]
            generated, info = reader.generate(question, evidence)
            answer, selection = answer_for_hero(question, generated, units(stream, evidence))
            prediction = dict(question_id=qid, status='completed', answers=[answer] if answer else [],
                              citations=[], retrieved_record_ids=list(dict.fromkeys(e.record_id for e in evidence)))
            attempt = dict(status='completed', candidate_count=1, **info)
            trace = dict(question_id=qid, status='completed', attempts_complete=True, llm_attempts=[attempt])
            details = dict(question_id=qid, source_split=split, generated_answer=generated,
                           answer_selection=selection, **info)
            for name, data in [('details', details), ('trace', trace), ('predictions', prediction)]:
                print(json.dumps(data, ensure_ascii=False), file=files[name], flush=True)
            if number % 20 == 0 or number == len(rows):
                print('Predictions', number, '/', len(rows), flush=True)


if __name__ == '__main__':
    main()
