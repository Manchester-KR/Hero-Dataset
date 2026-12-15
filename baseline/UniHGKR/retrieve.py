"""All-source UniHGKR-base retrieval for the HERO-QA questions from CompMix-IR dev and test."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from baseline.BM25.retrieval import render

ROOT = Path(__file__).resolve().parents[2]
QA = ROOT / 'Data/qa_pairs.jsonl'
MODEL = 'ZhishanQ/UniHGKR-base'
REVISION = 'cc3c74026b0434e6d34641e9b71a2fc30019c75f'
K = 100
INSTRUCTION = ('Given a {} domain question, retrieve relevant evidence that can answer '
               'the question from all knowledge sources: ')


def questions():
    rows = [json.loads(line) for line in QA.read_text().splitlines() if line.strip()]
    counts = Counter(row['source_split'] for row in rows)
    if counts != {'train': 272, 'dev': 82, 'test': 146} or len({r['question_id'] for r in rows}) != 500:
        raise ValueError('Expected Hero train/dev/test split labels and 500 unique IDs')
    return {r['question_id']: (r['question'], r['domain'], r['source_split'])
            for r in rows if r['source_split'] in ('dev', 'test')}


def corpus(path):
    with path.open('rb') as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            yield from render(json.loads(line), offset)


@torch.inference_mode()
def encode(model, tokenizer, texts, batch_size):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
    vectors = torch.empty((len(texts), 768), dtype=torch.float32)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        inputs = tokenizer([texts[i] for i in indices], padding=True, truncation=True,
                           max_length=512, return_tensors='pt').to(model.device)
        cls = model(**inputs).last_hidden_state[:, 0]
        vectors[indices] = torch.nn.functional.normalize(cls, dim=1).cpu()
        if start % (batch_size * 100) == 0:
            print('Encoded', min(start + batch_size, len(order)), '/', len(order), flush=True)
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    selected = questions()
    run.mkdir(parents=True, exist_ok=False)
    records = args.records.resolve()
    settings = dict(model=MODEL, revision=REVISION, instruction=INSTRUCTION, k=K,
                    records=str(records), qa_sha256=hashlib.sha256(QA.read_bytes()).hexdigest(),
                    query_batch=32, corpus_batch=256, max_tokens=512, pooling='normalized CLS')
    with records.open('rb') as stream:
        settings['records_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    evidence = list(corpus(records))
    print(len(evidence), 'evidences;', len(selected), 'questions', flush=True)
    settings['evidence_count'] = len(evidence)
    (run / 'settings.json').write_text(json.dumps(settings, indent=2))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).to('cuda').eval()
    queries = [INSTRUCTION.format(domain) + text for text, domain, _ in selected.values()]
    query_vectors = encode(model, tokenizer, queries, 32)
    vectors = encode(model, tokenizer, [item.text for item in evidence], 256)
    # Preserve corpus order for tied similarities.
    scores = query_vectors @ vectors.T
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite similarity')
    with (run / 'retrieval.tmp').open('w') as out:
        for qid, row in zip(selected, scores):
            indices = row.argsort(descending=True, stable=True)[:K].tolist()
            hits = [dict(evidence=asdict(evidence[i]), score=row[i].item()) for i in indices]
            print(json.dumps(dict(question_id=qid, hits=hits), ensure_ascii=False), file=out)
    (run / 'retrieval.tmp').replace(run / 'retrieval.jsonl')


if __name__ == '__main__':
    main()
