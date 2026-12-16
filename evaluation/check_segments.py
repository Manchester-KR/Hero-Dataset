"""Offline regression checks for the segment ranking and question-specific gold."""
from types import SimpleNamespace

from score import evaluate, validate_submissions
from segments import gold_segment_ids, segment_eligibility
from export_segments import chunk_rankings
from naive_rag.retrieval import retrieve

records = {
    'kg': ('kb', {}),
    'table@occ2': ('table', {'rows': [[{'text': 'same'}], [{'text': ' '}], [{'text': 'same'}]]}),
    'info': ('info', {'rows': [
        {'row_type': 'header', 'field': 'A/B', 'value': 'Title', 'row_idx': 0},
        {'row_type': 'normal', 'field': 'A/B', 'value': ' ', 'row_idx': 1},
        {'row_type': 'normal', 'field': 'A/B', 'value': 'value', 'row_idx': 2},
        {'row_type': 'image_caption', 'row_idx': 3, 'value': 'Caption'},
        {'row_type': 'normal', 'field': 'A/B', 'value': 'value', 'row_idx': 4},
    ]}),
}
eligible = segment_eligibility(records)
first, blank, last = [f'table@occ2#row={i}' for i in range(3)]
heading, empty, field, repeated = [f'info#field=A%2FB&occurrence={i}' for i in range(4)]
caption = 'info#row=3'
assert {uid for uid, ok in eligible.items() if ok} == {'kg', first, last, field, repeated}
gold = [
    {'source_record_id': 'table@occ2', 'selector': {'unit': 'table_row', 'row_index': 2}},
    {'source_record_id': 'info', 'selector': {'unit': 'infobox_field', 'field': 'A/B', 'field_occurrence': 2}},
    {'source_record_id': 'info', 'selector': {'unit': 'infobox_row', 'row_index': 3}},
]
positives = gold_segment_ids(gold, records, eligible)
assert set(positives) == {last, field}
whole = {'source_record_id': 'table@occ2', 'selector': {'unit': 'whole_table'}}
assert set(gold_segment_ids([*gold, whole], records, eligible)) == {first, last, field}

assets = {'segment_eligibility': eligible, 'records': records, 'context': {'gold_version': 'test'},
          'gold': {'q': {'relevant_segment_ids': positives, 'answer_items': [{'label': 'answer'}]}},
          'citation_maps': {'q': {}}}
row = {'question_id': 'q', 'answers': ['answer'],
       'retrieved_segment_ids': [blank, heading, empty, caption, first, first, last, repeated, field]}
submissions, errors = validate_submissions([row], assets)
assert not errors
_, [result] = evaluate(submissions, assets, k=2)
assert (result['retrieved_segments'], result['gold_segments']) == (4, 2)
assert result['Precision@2'] == result['MRR@2'] == .5
assert result['Recall@2'] == .5
assert result['Hit@2'] == result['Answer Set EM'] == 1
_, [result] = evaluate(submissions, assets, k=1)
assert result['Hit@1'] == result['MRR@1'] == 0
assert result['Precision@1'] == result['Recall@1'] == 0
_, [result] = evaluate({'q': {**row, 'retrieved_segment_ids': [caption, blank]}}, assets)
assert all(result[key] == 0 for key in ('Precision@50', 'Recall@50', 'Hit@50', 'MRR@50'))
for invalid in ('kg', ['table@occ2'], ['table@occ2#row=3'], ['info#field=A%2FB&occurrence=4'], [None]):
    assert validate_submissions([{**row, 'retrieved_segment_ids': invalid}], assets)[1]
assert validate_submissions([{'question_id': 'q', 'ranking': ['table@occ2']}], assets)[1]

# The second chunk overlaps the first. Its primary coverage still starts at the last row.
chunks = [{'chunk_id': 'c0', 'source_record_id': 'table@occ2', 'coverage': [{'unit_id': first}]},
          {'chunk_id': 'c1', 'source_record_id': 'table@occ2', 'coverage': [{'unit_id': last}],
           'overlap_from_chunk_id': 'c0'},
          {'chunk_id': 'c2', 'source_record_id': 'info', 'coverage': [{'unit_id': field}, {'unit_id': repeated}]}]
hits = [(chunks[1], 1), (chunks[2], .8), (chunks[0], .7)]
retrieval = retrieve('question', SimpleNamespace(encode=lambda *a, **kw: None),
                     SimpleNamespace(search=lambda vector: hits), 2)
assert retrieval['retrieved_segment_ids'] == [last, field, repeated]
rankings = {'q': retrieval['top_chunks']}
assert chunk_rankings(rankings, chunks)['q'] == retrieval['retrieved_segment_ids']
try:
    chunk_rankings(rankings, chunks[:2])
except ValueError as exc:
    assert 'Missing coverage' in str(exc)
else:
    raise AssertionError('Missing chunk coverage must fail')
print('PASS: segment eligibility, row identity, field occurrences, whole-table gold, deduplication and chunk order.')
