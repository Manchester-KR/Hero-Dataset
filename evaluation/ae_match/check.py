"""Offline integration checks for exact answers plus cited evidence."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
import score
import ae_match as support
from naive_rag.serialization.identity import statement_identity


KG = {'source': 'kb', 'subject_qid': 'Q1', 'subject_label': 'Film A',
      'pid': 'P495', 'property_label': 'country of origin',
      'value': {'type': 'entity', 'id': 'Q30', 'label': 'United States'},
      'statement_guid': 'Q1$country', 'rank': 'normal',
      'qualifiers': [{'pid': 'P585', 'label': 'point in time',
                      'value': {'type': 'string', 'text': '2020'}}],
      'wikidata_statement': {'id': 'Q1$country', 'rank': 'normal', 'type': 'statement',
          'mainsnak': {'snaktype': 'value', 'property': 'P495', 'datatype': 'wikibase-item',
              'datavalue': {'type': 'wikibase-entityid',
                            'value': {'entity-type': 'item', 'id': 'Q30'}}},
          'qualifiers': {'P585': [{'snaktype': 'value', 'property': 'P585', 'datatype': 'string',
                                  'datavalue': {'type': 'string', 'value': '2020'}}]}}}
KG['record_uid'] = statement_identity(KG)
KG_ID = KG['record_uid']
KG_CITATION = {'source_record_id': KG_ID, 'selector': {'unit': 'statement'}}


def citation(rid, **selector):
    return {'source_record_id': rid, 'selector': selector}


def check_rendering():
    duration = deepcopy(KG)
    duration.update(pid='P2047', property_label='duration', statement_guid='Q1$duration', qualifiers=[],
                    value={'type': 'quantity', 'amount': '+122', 'unit': 'http://www.wikidata.org/entity/Q7727'})
    duration['wikidata_statement'] = {'id': 'Q1$duration', 'rank': 'normal', 'type': 'statement',
        'mainsnak': {'snaktype': 'value', 'property': 'P2047', 'datatype': 'quantity',
            'datavalue': {'type': 'quantity', 'value': {
                'amount': '+122', 'unit': 'http://www.wikidata.org/entity/Q7727'}}}}
    duration['record_uid'] = duration_id = statement_identity(duration)
    evidence = support.cited_evidence([citation(duration_id, unit='statement')],
                                        {duration_id: ('kb', duration)})
    assert 'Value: +122 minute (Q7727)' in evidence[0]['content']

    records = {KG_ID: ('kb', KG),
                'table': ('table', {'source': 'table', 'evidence_id': 'table',
                    'page_title': 'Film A', 'section_path': ['Production'],
                    'header': [['Title', 'Country']],
                    'rows': [[{'text': 'Film A'}, {'text': 'Canada'}],
                             [{'text': 'Film A'}, {'text': 'United States'}]]}),
                'alternative-info': ('info', {'source': 'info', 'evidence_id': 'alternative-info',
                    'page_title': 'Film A', 'section_path': ['Overview'], 'rows': [
                        {'row_idx': 0, 'row_type': 'data', 'field': 'Country', 'value': 'United States'},
                        {'row_idx': 1, 'row_type': 'data', 'field': 'Country', 'value': 'Canada'},
                        {'row_idx': 2, 'row_type': 'image_caption', 'value': 'United States set'}]})}
    refs = [KG_CITATION, KG_CITATION, citation('table', unit='table_row', row_index=0),
            citation('table', unit='whole_table'),
            citation('alternative-info', unit='infobox_field', field='Country', field_occurrence=0),
            citation('alternative-info', unit='infobox_row', row_index=2)]
    kg, row, table, info, caption = support.cited_evidence(refs, records)
    assert all(x in kg['content'] for x in ('United States', 'point in time', '2020'))
    assert 'Canada' in row['content'] and 'United States' not in row['content']
    assert 'Canada' in table['content'] and 'United States' in table['content']
    assert 'United States' in info['content'] and 'Canada' not in info['content']
    assert 'United States set' in caption['content'] and 'Country:' not in caption['content']


class FakeJudge:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def prepare(self, messages):
        prompt = support.PROMPT.read_text()
        assert messages[0]['content'] in (prompt, prompt + '\n' + support.FORMAT_REMINDER)
        body = json.loads(messages[1]['content'])
        assert set(body) == {'question_id', 'question', 'predicted_answers', 'cited_evidence'}
        assert len(body['cited_evidence']) == 1
        assert 'Film A' in body['cited_evidence'][0]['context']
        self.requests.append(body)
        return body

    async def generate(self, prepared, seed, request_id):
        assert seed == 0
        return {'status': 'completed', 'final_response_text': next(self.responses)}

    async def close(self):
        pass


async def check(root):
    table = {'source': 'table', 'evidence_id': 'r', 'page_title': 'Film A',
             'header': [['Role', 'Names']], 'rows': [[{'text': 'Director'}, {'text': 'A and B'}],
                                                    [{'text': 'Actor'}, {'text': 'A and B'}]]}
    def prediction(qid, answers, index):
        ref = {'source_record_id': 'r', 'selector': {'unit': 'table_row', 'row_index': index}}
        return {'question_id': qid, 'answers': answers, 'citations': [] if index is None else [ref],
                'retrieved_segment_ids': ['r#row=0']}

    rows = [prediction('1', [' b ', 'A', 'A'], 0), prediction('2', ['A', 'B'], 1),
            prediction('3', ['A'], 0), prediction('4', ['A', 'B'], None),
            prediction('5', ['A', 'B', 'C'], 0)]
    gold = [{'label': 'A'}, {'label': 'B'}]
    ids = [p['question_id'] for p in rows]
    assets = {'samples': {q: {'question': 'Who directed Film A?', 'answers': gold} for q in ids},
              'records': {'r': ('table', table)}, 'segment_eligibility': {'r#row=0': True},
              'gold': {q: {'answer_items': gold, 'relevant_segment_ids': ['r#row=0']} for q in ids},
              'context': {'gold_version': 'unit'}, 'citation_maps': {q: {} for q in ids}}
    src = root / 'predictions.jsonl'
    score.write_jsonl(src, rows)
    runtime = root / 'runtime.yml'
    runtime.write_text('paths: {}\nexecution: {generation_concurrency: 1}\ngeneration:\n  llama_cpp:\n    model_path: mock.gguf\n')
    async def evaluate():
        return await run.evaluate_predictions(src, root / 'metrics', ae_match_runtime=runtime,
                                              ae_match=True)
    fake = FakeJudge(['true', 'invalid', 'invalid', 'invalid', 'false'])
    with patch.object(run, 'load_assets', return_value=assets), patch.object(
            support, 'verify_files'), patch(
            'ae_match.judge.make_generator', return_value=fake) as factory:
        first = await evaluate()
        assert first['status'] == 'pending_ae_match' and first['metrics'][support.METRIC] is None
        assert [x['question_id'] for x in fake.requests] == ['1', '2', '2']
        assert 'Actor' in fake.requests[1]['cited_evidence'][0]['content']
        assert 'Director' not in fake.requests[1]['cited_evidence'][0]['content']
        result = await evaluate()
        assert result['metrics']['Answer Set EM'] == 60 and result['metrics'][support.METRIC] == 20
        assert result['metrics']['Recall@50'] == 100
        assert await evaluate() == result and factory.call_count == 4
        assert [r['evidence_support'] for r in score.read_jsonl(root/'metrics/per_question.jsonl')] == [
            'true', 'false', 'skipped_em', 'no_citations', 'skipped_em']
        retry_cache = score.read_json(root/'metrics/ae_match_retry_cache.json')
        assert retry_cache['context']['judge_prompt'].endswith(support.FORMAT_REMINDER)
        assert len(retry_cache['decisions']) == 1
        assert not (root/'ae_match_cache.json').exists()
        bad = root / 'metrics/ae_match_cache.json'
        cache = score.read_json(bad)
        for change in ('prompt', 'label', 'duplicate'):
            modified = deepcopy(cache)
            if change == 'prompt':
                modified['context']['judge_prompt'] = 'unrelated prompt'
            elif change == 'label':
                modified['decisions'][0]['decision'] = 'invalid'
            else:
                modified['decisions'].append(modified['decisions'][0])
            score.write_json(bad, modified)
            try:
                await evaluate()
            except ValueError:
                pass
            else:
                raise AssertionError('Accepted incompatible cache')


if __name__ == '__main__':
    check_rendering()
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(check(Path(directory)))
    print('AE-Match checks passed.')
