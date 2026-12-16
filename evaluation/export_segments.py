"""Recover ranked segment IDs from archived HERO-QA baseline outputs."""
import argparse
import json
from pathlib import Path

from score import DEFAULT_DATA, read_jsonl
from naive_rag.chunking import chunk_documents
from naive_rag.prepare import build_labels, iter_sources, render_source


def rebuild_chunks(data_dir, parents):
    """Reproduce the paper's BGE-large packing for selected sources only."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        'BAAI/bge-large-en-v1.5', revision='d4aa6901d3a41ba39fb536a557fa166f842b0e09',
        local_files_only=True)
    labels = build_labels(lambda: iter_sources(data_dir))
    documents = (render_source(source, labels) for source in iter_sources(data_dir)
                 if source[0]['record_id'] in parents)
    yield from chunk_documents(documents, tokenizer, 512, cell_limit=100, overlap_ratio=0.1)


def json_rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def chunk_rankings(hits, chunks):
    needed = {hit['chunk_id'] for ranking in hits.values() for hit in ranking}
    coverage = {}
    for chunk in chunks:
        cid = chunk['chunk_id']
        if cid in needed:
            if cid in coverage:
                raise ValueError(f'Duplicate chunk ID: {cid}')
            coverage[cid] = chunk['source_record_id'], [item['unit_id'] for item in chunk['coverage']]
    missing = needed - coverage.keys()
    if missing:
        raise ValueError(f'Missing coverage for {len(missing)} ranked chunks')
    rankings = {}
    for qid, ranking in hits.items():
        units = []
        for hit in ranking:
            parent, ids = coverage[hit['chunk_id']]
            if parent != hit['source_record_id']:
                raise ValueError(f'Chunk source mismatch for {qid}')
            units.extend(ids)
        rankings[qid] = units
    return rankings


def rankings(args):
    files = {'bm25': 'details.jsonl', 'unihgkr': 'retrieval.jsonl', 'naive_rag': 'trace.jsonl'}
    result = {}
    for row in json_rows(args.run_dir / files[args.method]):
        qid = row['question_id']
        if qid in result:
            raise ValueError(f'Duplicate retrieval for {qid}')
        if args.method == 'bm25':
            result[qid] = [item['unit_id'] for item in row['evidence_scores']]
        elif args.method == 'unihgkr':
            result[qid] = [hit['evidence']['unit_id'] for hit in row['hits']]
        else:
            result[qid] = row['retrieval']['top_chunks']
    if args.method != 'naive_rag':
        return result
    parents = {hit['source_record_id'] for hits in result.values() for hit in hits}
    chunks = json_rows(args.chunk_map) if args.chunk_map else rebuild_chunks(args.data_dir, parents)
    return chunk_rankings(result, chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['bm25', 'unihgkr', 'naive_rag'], required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--chunk-map', type=Path, help='Original index chunk_map.jsonl')
    group.add_argument('--rebuild-bge-large', action='store_true', help='Reconstruct paper chunk boundaries offline')
    args = parser.parse_args()
    if (args.method == 'naive_rag') != bool(args.chunk_map or args.rebuild_bge_large):
        parser.error('Specify --chunk-map or --rebuild-bge-large for Naive RAG only')
    rows = read_jsonl(args.run_dir / 'predictions.jsonl')
    ranked = rankings(args)
    if not rows or len(rows) != len(ranked) or {row['question_id'] for row in rows} != ranked.keys():
        parser.error('Expected matching, unique prediction and retrieval question IDs')
    if any('retrieved_segment_ids' in row for row in rows):
        parser.error('Predictions already contain segment rankings')
    with args.output.open('x', encoding='utf-8') as stream:
        for row in rows:
            prediction = {key: row[key] for key in ('question_id', 'status', 'answers', 'answer_text', 'citations')
                          if key in row}
            prediction['retrieved_segment_ids'] = ranked[row['question_id']]
            print(json.dumps(prediction, ensure_ascii=False), file=stream)


if __name__ == '__main__':
    main()
