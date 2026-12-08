"""Offline atomic-KG serialization, retrieval/context and cache checks; no models."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))
from naive_rag.chunking import chunk_documents
from naive_rag.config import load_config
from naive_rag.context import SerializedRecords, build_context, parse_answer
from naive_rag.generation import build_messages
from naive_rag.index import Index as StoredIndex, build_index
from naive_rag.prepare import SERIALIZATION_VERSION, iter_sources, serialize_repository, validate_document
from naive_rag.retrieval import retrieve
from naive_rag.serialization.kg import serialize_kg
from naive_rag.serialization.identity import statement_identity, validate_atomic_record


def reject(call, message):
    try:
        call()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError('Invalid input accepted: ' + message)


qualifiers = {'P580': [{'snaktype': 'value', 'property': 'P580', 'datavalue': {
    'type': 'time', 'value': {'time': '+1999-00-00T00:00:00Z', 'precision': 9,
                            'calendarmodel': 'http://www.wikidata.org/entity/Q1985727'}}}]}
statement = {'source': 'kb', 'statement_guid': 'Q1$fixture',
             'subject_qid': 'Q1', 'subject_label': 'Subject', 'pid': 'P1', 'property_label': 'Relation',
             'value': {'type': 'entity', 'id': 'Q2', 'label': 'Value'}, 'rank': 'normal',
             'qualifiers': [{'pid': 'P580', 'value': {'type': 'time', 'time': '+1999-00-00T00:00:00Z',
                                                   'precision': 9, 'calendar': 'http://www.wikidata.org/entity/Q1985727'}}],
             'wikidata_statement': {'id': 'Q1$fixture', 'type': 'statement', 'mainsnak': {'snaktype': 'value', 'property': 'P1',
                 'datatype': 'wikibase-item', 'datavalue': {'type': 'wikibase-entityid',
                 'value': {'id': 'Q2', 'entity-type': 'item', 'numeric-id': 2}}},
                                   'qualifiers': qualifiers, 'rank': 'normal', 'references': [{'fixture': True}]}}
statement['record_uid'] = rid = statement_identity(statement)
other = deepcopy(statement)
other.update(statement_guid='Q1$other', pid='P2', property_label='Other relation', qualifiers=[])
other['wikidata_statement'] = {'id': 'Q1$other', 'type': 'statement', 'mainsnak': {
    **deepcopy(statement['wikidata_statement']['mainsnak']), 'property': 'P2'}, 'rank': 'normal'}
other['record_uid'] = other_id = statement_identity(other)
original = deepcopy(statement)
document = serialize_kg(rid, statement)
assert statement == original
assert len(document['units']) == 1
unit = document['units'][0]
assert unit['unit_id'] == rid and unit['selector'] == {'unit': 'statement'}
assert 'P580' in unit['text'] and '1999' in unit['text']
assert unit['metadata']['qualifiers_raw'] == qualifiers
assert unit['metadata']['references'] == [{'fixture': True}]
assert unit['metadata']['value'] == statement['value']
validate_document(document, {'record_id': rid, 'source': 'kb'}, statement)
for field in ('targets', 'multi_target'):
    reject(lambda field=field: serialize_kg(rid, {**statement, field: []}), 'atomic KG record')
reject(lambda: serialize_kg('kb-record:old', statement), 'record_uid')
reject(lambda: serialize_kg(rid, {**statement, 'record_uid': other_id}), 'record_uid')
reject(lambda: serialize_kg(rid, {**statement, 'wikidata_statement': {}}), 'raw Wikidata snak')
for changed in ({**statement, 'value': {'type': 'entity', 'id': 'Q3'}},
                {**statement, 'qualifiers': []}):
    reject(lambda changed=changed: validate_atomic_record(changed), 'disagree')
    reject(lambda changed=changed: serialize_kg(rid, changed), 'disagree')
changed = deepcopy(document)
changed['units'][0]['metadata']['qualifiers_raw'] = {}
reject(lambda: validate_document(changed, {'record_id': rid, 'source': 'kb'}, statement), 'lost original qualifier')


class Tokenizer:
    def encode(self, text, **kwargs):
        return [ord(char) for char in text]
    def decode(self, tokens, **kwargs):
        return ''.join(map(chr, tokens))
    def __call__(self, text, **kwargs):
        return {'offset_mapping': [(i, i + 1) for i in range(len(text))]}


with tempfile.TemporaryDirectory(prefix='hero-atomic-baseline-check-') as directory:
    directory = Path(directory)
    data = directory / 'Data'
    corpus = data / 'data_repository'
    corpus.mkdir(parents=True)
    (corpus / 'kg.jsonl').write_text(json.dumps(statement) + '\n' + json.dumps(other) + '\n')
    (corpus / 'tables.jsonl').write_text(json.dumps({'source': 'table', 'evidence_id': 'table:fixture',
        'header': [['Name']], 'rows': [[{'text': 'Full cell'}]]}) + '\n')
    (corpus / 'infoboxes.jsonl').write_text(json.dumps({'source': 'info', 'evidence_id': 'info:fixture',
        'rows': [{'row_idx': 0, 'row_type': 'field', 'field': 'Name', 'value': 'Full field'}]}) + '\n')
    for filename in ('qa_pairs.jsonl', 'evidence_annotations.jsonl'):
        (data / filename).write_text('unreadable metadata')
    assert len(list(iter_sources(data))) == 4
    output = directory / 'serialized'
    summary = serialize_repository(data, output, workers=1)
    assert summary['serialization_version'] == SERIALIZATION_VERSION
    assert summary['source_records_by_type'] == {'info': 1, 'kb': 2, 'table': 1}
    assert summary['units_by_type'] == {'info': 1, 'kb': 2, 'table': 1}
    assert summary['gold_used_for_serialization'] is False
    records = SerializedRecords(output / 'records.jsonl')
    chunks = list(chunk_documents([records[rid], records[other_id]], Tokenizer(), 512, overlap_ratio=0.1))
    assert {chunk['source_record_id'] for chunk in chunks} == {rid, other_id}
    assert all(cover['unit_id'] == chunk['source_record_id'] and cover['selector'] == {'unit': 'statement'}
               for chunk in chunks for cover in chunk['coverage'])
    class Embedder:
        def encode(self, *args, **kwargs):
            return []
    class Index:
        def search(self, *args):
            return [(chunk, 1 - index / 10) for index, chunk in enumerate(chunks)]
    retrieval = retrieve('Question?', Embedder(), Index(), 1)
    assert retrieval['context_record_ids'] == [rid]
    assert retrieval['retrieved_record_ids'] == [rid, other_id]
    context, labels = build_context(retrieval['context_record_ids'], records)
    assert labels == {'E1': {'source_record_id': rid, 'selector': {'unit': 'statement'}}}
    assert 'Other relation' not in context and '1999' in context
    assert parse_answer('{"answers":["Value"],"citations":["E1"]}', labels)[1] == list(labels.values())
    assert len(build_messages('Question?', context)) == 8
    old = directory / 'old'
    old.mkdir()
    (old / 'summary.json').write_text('{"serialization_version":"naive-rag-fixed-serialization-v2"}')
    reject(lambda: build_index({'serialization': {'version': SERIALIZATION_VERSION}}, directory / 'index', old),
           'incompatible version')
    (old / 'manifest.json').write_text(json.dumps({'settings': {
        'serialization_version': 'naive-rag-fixed-serialization-v2'}}))
    reject(lambda: StoredIndex(old, load_config()), 'index settings differ')
    old_record = {**document, 'serialization_version': 'naive-rag-fixed-serialization-v2'}
    (old / 'records.jsonl').write_text(json.dumps(old_record) + '\n')
    reject(lambda: SerializedRecords(old / 'records.jsonl'), 'incompatible version')
    (corpus / 'kg.jsonl').write_text(json.dumps({**statement, 'targets': [statement]}) + '\n')
    reject(lambda: list(iter_sources(data)), 'atomic KG record')
    (directory / 'method.yml').write_text((HERE / 'configs/method.yml').read_text().replace(
        SERIALIZATION_VERSION, 'naive-rag-fixed-serialization-v2'))
    (directory / 'experiment.yml').write_text('method_config: method.yml\n')
    reject(lambda: load_config(experiment=directory / 'experiment.yml'), 'atomic-KG serialization version')

print('PASS: atomic statements preserve content and selectors; retrieval/context stay atomic; legacy data and caches fail.')
