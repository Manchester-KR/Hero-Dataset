"""Offline format checks using synthetic data; no models or external services."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'evaluation'), str(ROOT / 'baseline/naive_rag/src')]
from score import load_assets
from naive_rag.serialization.identity import statement_identity
from naive_rag.prepare import iter_sources


def kg_record(object_id):
    row = {'source': 'kb', 'subject_qid': 'Q1', 'subject_label': 'Subject',
           'pid': 'P1', 'property_label': 'Relation',
           'value': {'type': 'entity', 'id': object_id, 'label': object_id},
           'statement_guid': 'Q1$' + object_id, 'rank': 'normal',
           'wikidata_statement': {'id': 'Q1$' + object_id, 'rank': 'normal',
               'type': 'statement', 'mainsnak': {'snaktype': 'value', 'property': 'P1',
                   'datatype': 'wikibase-item', 'datavalue': {
                       'type': 'wikibase-entityid', 'value': {'entity-type': 'item', 'id': object_id}}}}}
    row['record_uid'] = statement_identity(row)
    return row


kg, kg_noise = kg_record('Q2'), kg_record('Q3')
kg_id = kg['record_uid']
corpus = {
    'kg.jsonl': [kg, kg_noise],
    'tables.jsonl': [{'source': 'table', 'evidence_id': rid, 'rows': [[{'text': 'value'}]]}
                     for rid in ('table', 'table-noise')],
    'infoboxes.jsonl': [{'source': 'info', 'evidence_id': rid,
                        'rows': [{'field': 'Name', 'value': 'value', 'row_idx': 0, 'row_type': 'normal'}]}
                       for rid in ('info', 'info-noise')],
}
descriptors = [
    (kg_id, 'kb', 'kg.jsonl', {'unit': 'statement'}),
    ('table', 'table', 'tables.jsonl', {'unit': 'table_row', 'row_index': 0}),
    ('info', 'info', 'infoboxes.jsonl', {'unit': 'infobox_field', 'field': 'Name', 'field_occurrence': 0}),
]
annotations = []
for index, (rid, source, file, selector) in enumerate(descriptors, 1):
    for noise in (False, True):
        record_id = kg_noise['record_uid'] if source == 'kb' and noise else rid + ('-noise' if noise else '')
        annotations.append({'source_record_id': record_id,
                            'source_type': source, 'repository_file': 'data_repository/' + file,
                            'upstream': {}, 'collection': f'distractor_{index}' if noise else 'golden_evidence',
                            'gold_units': [] if noise else [{'ref': rid if source == 'kb' else 'manual-ref-' + rid,
                                                            'selector': selector}]})
qa = [{'question_id': str(i), 'question': 'Which value?', 'answers': [{'id': '', 'label': 'value'}],
       'domain': 'movies', 'evidence_refs': [rid if source == 'kb' else 'manual-ref-' + rid
                                          for rid, source, *_ in descriptors]}
      for i in range(500)]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


with tempfile.TemporaryDirectory(prefix='hero-data-check-') as directory:
    data = Path(directory)
    for name, rows in corpus.items():
        write(data / 'data_repository' / name, rows)
    write(data / 'qa_pairs.jsonl', qa)
    write(data / 'evidence_annotations.jsonl', annotations)
    assets = load_assets(data)
    assert assets['context']['dataset_version'] == 'custom'
    assert assets['context']['data_format_version'] == 'custom'
    assert assets['context']['gold_version'] == 'custom'
    assert len(assets['gold']) == 500 and len(assets['records']) == 6
    assert assets['gold']['0']['relevant_segment_ids'] == sorted([
        'info#field=Name&occurrence=0', kg_id, 'table#row=0'])
    assert assets['gold']['0']['evidence'] == assets['gold']['499']['evidence']
    assert assets['gold']['0']['evidence'][0]['source_record_id'] == kg_id
    assert set(assets['citation_maps']['0']) == {kg_id, 'table#row=0', '["info","Name",0]'}

    # Display labels do not change fact identity, but do change model input/cache identity.
    write(data / 'data_repository/kg.jsonl', [{**kg, 'subject_label': 'Changed display'}, kg_noise])
    assert load_assets(data)['context']['data_fingerprint'] != assets['context']['data_fingerprint']
    write(data / 'data_repository/kg.jsonl', corpus['kg.jsonl'])

    with_split = [{**row, 'source_split': ('train', 'dev', 'test')[i % 3]} for i, row in enumerate(qa)]
    write(data / 'qa_pairs.jsonl', with_split)
    updated = load_assets(data)
    assert updated['context']['dataset_version'] == 'custom'
    assert updated['context']['data_format_version'] == '1.0.0'
    assert updated['context']['data_fingerprint'] != assets['context']['data_fingerprint']
    assert updated['gold'] == assets['gold']
    write(data / "qa_pairs.jsonl", qa[:1])
    assert list(load_assets(data)["gold"]) == ["0"]
    invalid = []
    invalid.append(([qa[0], *with_split[1:]], annotations, 'source_split'))
    invalid.append(([{**qa[0], 'source_split': 'invalid'}, *with_split[1:]], annotations, 'source_split'))
    altered_qa = deepcopy(qa)
    altered_qa[0]['evidence_refs'] = ['missing']
    invalid.append((altered_qa, annotations, 'known evidence_refs'))
    altered_qa = deepcopy(qa)
    altered_qa[0]['evidence_refs'].append(kg_id)
    invalid.append((altered_qa, annotations, 'unique, known evidence_refs'))
    invalid.append((qa, annotations + [annotations[0]], 'duplicate annotated'))
    invalid.append((qa, annotations[:-1], 'cover every'))
    for field, value, message in (
            ('collection', 'distractor_1', 'collection conflicts'),
            ('repository_file', 'data_repository/wrong.jsonl', 'source or provenance mismatch'),
            ('gold_units', [{'ref': kg_id, 'selector': {'unit': 'statement_target', 'target_index': 2}}],
             'KG gold ref must'),
            ('gold_units', annotations[0]['gold_units'] * 2, 'duplicate annotated evidence ref')):
        altered = deepcopy(annotations)
        altered[0][field] = value
        invalid.append((qa, altered, message))
    altered = deepcopy(annotations)
    altered[2]['gold_units'].append({'ref': 'unused', 'selector': descriptors[1][3]})
    invalid.append((qa, altered, 'must be referenced'))
    for questions, labels, message in invalid:
        write(data / 'qa_pairs.jsonl', questions)
        write(data / 'evidence_annotations.jsonl', labels)
        try:
            load_assets(data)
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError('Malformed data accepted: ' + message)

    write(data / 'qa_pairs.jsonl', qa)
    write(data / 'evidence_annotations.jsonl', annotations)
    for changed in ({**kg, 'targets': [kg]}, {**kg, 'multi_target': False},
                    {**kg, 'record_uid': 'kb-record:legacy'},
                    {**kg, 'value': {'type': 'entity', 'id': 'Q999', 'label': 'tampered'}}):
        write(data / 'data_repository/kg.jsonl', [changed, kg_noise])
        try:
            load_assets(data)
        except ValueError:
            pass
        else:
            raise AssertionError('Legacy or tampered KG record accepted')
    write(data / 'data_repository/kg.jsonl', corpus['kg.jsonl'])

    # Preparing retrieval sources must never read answers or evidence labels.
    (data / 'qa_pairs.jsonl').write_text('invalid metadata')
    (data / 'evidence_annotations.jsonl').write_text('invalid metadata')
    assert len(list(iter_sources(data))) == 6

print('PASS: atomic KG references, shared/manual joins, malformed labels and legacy/tampered KG rejection; preparation reads only corpus files.')
