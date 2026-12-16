"""Rank primary segments by chunk rank and source order within the chunk."""


def retrieve(question, embedder, index, chunk_k):
    hits = index.search(embedder.encode([question], query=True))[:chunk_k]
    return {
        'context_record_ids': list(dict.fromkeys(chunk['source_record_id'] for chunk, _ in hits)),
        'retrieved_segment_ids': [item['unit_id'] for chunk, _ in hits for item in chunk['coverage']],
        'top_chunks': [{'chunk_id': chunk['chunk_id'], 'source_record_id': chunk['source_record_id'], 'score': score}
                       for chunk, score in hits],
        'search_scope': 'all_chunks_exact',
    }
