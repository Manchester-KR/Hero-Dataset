"""Offline assertions for joint answer/evidence judgments; no GPU, models or API calls."""
import asyncio
from copy import deepcopy
import json
import os

import httpx
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'evaluation'), str(ROOT / 'baseline/naive_rag/src')]
import answer_llm
import judge
from naive_rag.serialization.identity import statement_identity
from naive_rag.config import load_config

BASE = load_config()
BASE['generation'].update(retries=0, retry_delay_seconds=0, request_timeout_seconds=0.1)


def runtime(_=None):
    return deepcopy(BASE)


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


def assets():
    return {'gold': {str(i): {} for i in range(1, 501)},
            'samples': {str(i): {'question': 'Which country?', 'answers': [{'id': 'Q30', 'label': 'United States'}]}
                        for i in range(1, 501)},
            'records': deepcopy({KG_ID: ('kb', KG),
                'table': ('table', {'source': 'table', 'evidence_id': 'table',
                    'page_title': 'Film A', 'section_path': ['Production'],
                    'header': [['Title', 'Country']],
                    'rows': [[{'text': 'Film A'}, {'text': 'Canada'}],
                             [{'text': 'Film A'}, {'text': 'United States'}]]}),
                'alternative-info': ('info', {'source': 'info', 'evidence_id': 'alternative-info',
                    'page_title': 'Film A', 'section_path': ['Overview'], 'rows': [
                        {'row_idx': 0, 'row_type': 'data', 'field': 'Country', 'value': 'United States'},
                        {'row_idx': 1, 'row_type': 'data', 'field': 'Country', 'value': 'Canada'},
                        {'row_idx': 2, 'row_type': 'image_caption', 'value': 'United States set'}]})}),
            'citation_maps': {str(i): {} for i in range(1, 501)},
            'context': {'gold_version': 'offline-check', 'evaluator_version': 'fixture-v1',
                        'data_fingerprint': 'fixture-data'}}


def prediction(text, **kwargs):
    return {'status': 'completed', 'answer_text': text, 'answers': [],
            'citations': [deepcopy(KG_CITATION)], **kwargs}


class FakeGenerator:
    def __init__(self, responses):
        self.responses = responses
        self.identity = {'backend': 'fake', 'model': 'local-qwen', 'revision': 'fixed'}
        self.last_usage = {}
        self.prepared = []
        self.closed = False

    def prepare(self, messages):
        assert len(messages) == 2
        payload = json.loads(messages[1]['content'])
        assert payload['gold_answer_items'] == ['United States']
        assert isinstance(payload['predicted_answers'], list)
        assert isinstance(payload['cited_evidence'], list)
        for evidence in payload['cited_evidence']:
            assert set(evidence) == {'source_record_id', 'source_type', 'selector', 'context', 'content'}
            assert isinstance(evidence['context'], str) and isinstance(evidence['content'], str)
        self.prepared.append(payload)
        return payload

    async def generate(self, payload, seed, request_id):
        assert seed == 0
        response = self.responses[payload['question_id']]
        if isinstance(response, Exception):
            raise response
        text = response if isinstance(response, str) else json.dumps(response)
        return {'status': 'completed', 'final_response_text': text,
                'usage': {'input_tokens': 20, 'output_tokens': 10, 'total_tokens': 30},
                'metadata': {'model': 'local-qwen'}}

    async def close(self):
        self.closed = True


def factory(fake):
    def make(config):
        hf = config['generation']['llama_cpp']
        assert config['generation']['backend'] == 'llama_cpp'
        assert hf['profile'] == 'non_thinking'
        assert hf['sampling_profiles']['non_thinking'] == BASE['generation']['llama_cpp']['sampling_profiles']['non_thinking']
        assert hf['sampling_profiles']['non_thinking']['do_sample'] is True
        assert hf['sampling_profiles']['non_thinking']['enable_thinking'] is False
        assert hf['max_new_tokens_by_mode']['non_thinking'] <= 16
        assert hf['input_token_budget'] + max(hf['max_new_tokens_by_mode'].values()) <= hf['context_window_tokens']
        return fake
    return make


async def check():
    duration = deepcopy(KG)
    duration.update(pid='P2047', property_label='duration', statement_guid='Q1$duration', qualifiers=[],
                    value={'type': 'quantity', 'amount': '+122', 'unit': 'http://www.wikidata.org/entity/Q7727'})
    duration['wikidata_statement'] = {'id': 'Q1$duration', 'rank': 'normal', 'type': 'statement',
        'mainsnak': {'snaktype': 'value', 'property': 'P2047', 'datatype': 'quantity',
            'datavalue': {'type': 'quantity', 'value': {
                'amount': '+122', 'unit': 'http://www.wikidata.org/entity/Q7727'}}}}
    duration['record_uid'] = duration_id = statement_identity(duration)
    evidence = answer_llm.cited_evidence([citation(duration_id, unit='statement')],
                                        {duration_id: ('kb', duration)})
    assert 'Value: +122 minute (Q7727)' in evidence[0]['content']

    with tempfile.TemporaryDirectory(prefix='hero-answer-llm-check-') as directory:
        out = Path(directory)
        data = assets()
        submissions = {'1': prediction('The USA.'),
                       '2': {'answers': ['United States'], 'citations': [deepcopy(KG_CITATION)]},
                       '3': prediction(''),
                       '4': prediction('United States', status='timeout')}
        with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator') as make:
            offline = await answer_llm.evaluate_answer_llm(submissions, data, out / 'offline')
            assert offline['metric'] is None and offline['pending_questions'] == 3
            assert offline['per_question']['3'] == {'score': None, 'decision': 'pending'}
            assert offline['per_question']['4']['score'] == 0
            make.assert_not_called()
            try:
                await answer_llm.evaluate_answer_llm({}, data, out / "zero", execute=True)
            except ValueError as exc:
                assert "at least one" in str(exc)
            else:
                raise AssertionError("Empty predictions accepted")
            make.assert_not_called()
        fake = FakeGenerator({'1': 'equivalent', '2': ' equivalent\n', '3': 'different'})
        with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator', side_effect=factory(fake)) as make:
            scored = await answer_llm.evaluate_answer_llm(submissions, data, out / 'scored', execute=True)
            assert scored['metric'] == 50 and scored['pending_questions'] == 0
            assert fake.closed and fake.prepared[0]['prediction_text'] == 'The USA.'
            assert fake.prepared[1]['prediction_text'] == '["United States"]'
            assert fake.prepared[1]['predicted_answers'] == ['United States']
            assert fake.prepared[2]['prediction_text'] == ''
            evidence = fake.prepared[0]['cited_evidence'][0]
            assert evidence['source_record_id'] == KG_ID and evidence['source_type'] == 'kb'
            assert 'United States' in evidence['content'] and 'point in time' in evidence['content']
            assert '2020' in evidence['content'] and 'Type: KG' in evidence['context']
            assert make.call_count == 1
            assert all(set(row) == {'score', 'decision'} for row in scored['per_question'].values())
            assert scored['context']['judge_config']['response_format'] == 'strict_binary_label'
            cache = json.loads((out / 'scored/answer_llm_cache.json').read_text())
            assert all(set(row) == {'cache_key', 'decision'} for row in cache['decisions'])
        with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator') as make:
            cached = await answer_llm.evaluate_answer_llm(submissions, data, out / 'scored', execute=True)
            assert cached['metric'] == 50
            make.assert_not_called()
            changed = deepcopy(submissions)
            changed['1']['answer_text'] = 'Canada'
            assert (await answer_llm.evaluate_answer_llm(changed, data, out / 'scored'))['pending_questions'] == 1
            raw_answers_changed = deepcopy(submissions)
            raw_answers_changed['1']['answers'] = ['United States', 'Canada']
            assert (await answer_llm.evaluate_answer_llm(raw_answers_changed, data, out / 'scored'))['pending_questions'] == 1
            gold_changed = deepcopy(data)
            gold_changed['samples']['1']['answers'][0]['label'] = 'Canada'
            assert (await answer_llm.evaluate_answer_llm(submissions, gold_changed, out / 'scored'))['pending_questions'] == 1
            citations_changed = deepcopy(submissions)
            citations_changed['1']['citations'] = [citation('table', unit='table_row', row_index=1)]
            assert (await answer_llm.evaluate_answer_llm(citations_changed, data, out / 'scored'))['pending_questions'] == 1
            source_changed = deepcopy(data)
            source_changed['records'][KG_ID][1]['subject_label'] = 'Changed source context'
            assert (await answer_llm.evaluate_answer_llm(submissions, source_changed, out / 'scored'))['pending_questions'] == 3
        changed_sampling = deepcopy(BASE)
        changed_sampling['generation']['llama_cpp']['sampling_profiles']['non_thinking']['temperature'] = 0.6
        with patch('naive_rag.config.load_config', return_value=changed_sampling):
            try:
                await answer_llm.evaluate_answer_llm(submissions, data, out / 'scored')
            except ValueError as exc:
                assert 'new cache path' in str(exc)
            else:
                raise AssertionError('Different sampling parameters must not reuse cached decisions')
        changed_config = deepcopy(BASE)
        changed_config['generation']['llama_cpp']['model_revision'] = 'different-checkpoint'
        with patch('naive_rag.config.load_config', return_value=changed_config):
            try:
                await answer_llm.evaluate_answer_llm(submissions, data, out / 'scored')
            except ValueError as exc:
                assert 'new cache path' in str(exc)
            else:
                raise AssertionError('A different model must not reuse cache')
        cases = {'1': 'invalid label', '2': 'uncertain', '3': 'different', '4': TimeoutError(),
                 '5': {'decision':'equivalent','reason':'JSON is not a label.'}}
        fake = FakeGenerator(cases)
        with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator', side_effect=factory(fake)):
            pending = await answer_llm.evaluate_answer_llm({qid: prediction('some answer') for qid in cases}, data, out / 'bad', execute=True)
            assert pending['metric'] is None and pending['pending_questions'] == 4
            assert pending['per_question']['3'] == {'score':0, 'decision':'different'}
            for qid in ('1', '2', '4', '5'):
                assert pending['per_question'][qid] == {'score':None, 'decision':'pending'}
        retry = FakeGenerator({'2': 'different'})
        with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator', side_effect=factory(retry)) as make:
            cached_different = await answer_llm.evaluate_answer_llm({'2': prediction('some answer'), '3': prediction('some answer')}, data, out / 'bad', execute=True)
            assert cached_different['metric'] == 0 and cached_different['pending_questions'] == 0
            assert [payload['question_id'] for payload in retry.prepared] == ['2']
            make.assert_called_once()
        with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator', side_effect=ValueError('No GPU')):
            try:
                await answer_llm.evaluate_answer_llm({'1': prediction('USA')}, data, out / 'unavailable', execute=True)
            except ValueError as exc:
                assert str(exc) == 'No GPU'
            else:
                raise AssertionError('Judge initialization errors must not become pending scores')
            assert not list((out / 'unavailable').glob('*.jsonl'))
        partial = FakeGenerator({'1': 'equivalent', '2': RuntimeError('Judge unavailable')})
        with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator', return_value=partial):
            resumed = await answer_llm.evaluate_answer_llm({'1': prediction('USA'), '2': prediction('USA')},
                                                          data, out / 'partial', execute=True)
            assert partial.closed and resumed['pending_questions'] == 1
            assert resumed['per_question']['1'] == {'score': 1, 'decision': 'equivalent'}
            assert resumed['per_question']['2'] == {'score': None, 'decision': 'pending'}
        unwritable = FakeGenerator({'1': 'equivalent'})
        with patch('naive_rag.config.load_config', side_effect=runtime), \
             patch.object(judge, 'make_generator', return_value=unwritable), \
             patch.object(judge, 'write_json', side_effect=OSError('cache is not writable')):
            try:
                await answer_llm.evaluate_answer_llm({'1': prediction('USA')}, data, out / 'unwritable', execute=True)
            except OSError:
                pass
            else:
                raise AssertionError('Cache persistence errors must not become pending model scores')
        assert unwritable.closed
        context = scored['context']
        assert context['assets'] == data['context']
        assert context['evaluator_version'] == 'hero-answer-evidence-v5-en'
        assert context['judge_config']['judge_version'] == 'hero-answer-evidence-v5-en'
        old_format_context = deepcopy(context)
        old_format_context['judge_config']['response_format'] = 'binary_label'
        old_format_cache = out / 'old-format-cache.json'
        old_format_cache.write_text(json.dumps({'context': old_format_context, 'decisions': cache['decisions']}))
        try:
            judge.load_judgments(old_format_cache, old_format_context)
        except ValueError:
            pass
        else:
            raise AssertionError('Caches using the former label format must be rejected')
        legacy_context = deepcopy(context)
        legacy_context['evaluator_version'] = legacy_context['judge_config']['judge_version'] = 'hero-answer-evidence-v4-en'
        legacy_cache = out / 'legacy-semantic-shortcuts-cache.json'
        legacy_cache.write_text(json.dumps({'context': legacy_context, 'decisions': cache['decisions']}))
        with patch('naive_rag.config.load_config', side_effect=runtime):
            try:
                await answer_llm.evaluate_answer_llm(submissions, data, out / 'legacy', cache_path=legacy_cache)
            except ValueError as exc:
                assert 'new cache path' in str(exc)
            else:
                raise AssertionError('v4 decisions must not satisfy the LLM-only semantic policy in v5')
        malformed = out / 'malformed-cache.json'
        good_row = cache['decisions'][0]
        for rows in ([{**good_row, 'reason': 'Unexpected field'}],
                     [{**good_row, 'decision': 'uncertain'}],
                     [{**good_row, 'decision': ['equivalent']}],
                     [{**good_row, 'cache_key': 1}], [good_row, good_row]):
            malformed.write_text(json.dumps({'context': context, 'decisions': rows}))
            try:
                judge.load_judgments(malformed, context)
            except ValueError:
                pass
            else:
                raise AssertionError('Malformed binary cache must be rejected')
        changed_assets = deepcopy(data)
        changed_assets['context']['evaluator_version'] = 'fixture-v2'
        with patch('naive_rag.config.load_config', side_effect=runtime):
            try:
                await answer_llm.evaluate_answer_llm(submissions, changed_assets, out / 'scored')
            except ValueError:
                pass
            else:
                raise AssertionError('A changed matching version must not reuse cache')
        await check_grounding(out, data)
        await check_api(out, data)
        assert not list(out.rglob('*.jsonl'))
        for cache_path in out.rglob('answer_llm_cache.json'):
            document = json.loads(cache_path.read_text())
            assert set(document) == {'context', 'decisions'}
            assert all(set(row) == {'cache_key', 'decision'} for row in document['decisions'])
            assert all(secret not in cache_path.read_text() for secret in ('fixture-secret', 'private-thinking', 'private-usage'))
        print('PASS: joint answer/evidence local/API judging, citation isolation, alternative support, strict caches/config, failures, no judge logs/telemetry, and backend isolation')


async def check_grounding(out, data):
    class SupportJudge(FakeGenerator):
        async def generate(self, payload, seed, request_id):
            # The fake checks both inputs independently; gold labels alone cannot establish support.
            correct = payload['prediction_text'] in ('USA', 'United States')
            correct = correct and all(item in ('USA', 'United States') for item in payload['predicted_answers'])
            supported = any('United States' in evidence['content'] for evidence in payload['cited_evidence'])
            return {'status': 'completed', 'final_response_text': 'equivalent' if correct and supported else 'different'}

    table_row = lambda index: citation('table', unit='table_row', row_index=index)
    info_field = lambda occurrence: citation('alternative-info', unit='infobox_field',
                                            field='Country', field_occurrence=occurrence)
    submissions = {
        '1': prediction('USA', citations=[]),
        '2': prediction('USA', citations=[table_row(0)]),
        '3': prediction('USA', citations=[table_row(1)]),
        '4': prediction('USA', citations=[info_field(0)]),
        '5': prediction('USA', citations=[table_row(1), info_field(0)]),
        '6': prediction('Canada'),
        '7': prediction('USA', citations=[citation('table', unit='whole_table')]),
        '8': prediction('USA', citations=[citation('alternative-info', unit='infobox_row', row_index=2)]),
        '9': prediction('USA', citations=[info_field(1)]),
        '10': {'status': 'completed', 'answer_text': 'USA'},
        '11': prediction('USA', answers=['United States', 'Canada']),
    }
    fake = SupportJudge({})
    with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator', return_value=fake):
        result = await answer_llm.evaluate_answer_llm(submissions, data, out / 'grounding', execute=True)
    assert result['metric'] == 100 * 5 / 11 and result['pending_questions'] == 0
    for qid in ('1', '2', '6', '9', '10', '11'):
        assert result['per_question'][qid] == {'score': 0, 'decision': 'different'}
    for qid in ('3', '4', '5', '7', '8'):
        assert result['per_question'][qid] == {'score': 1, 'decision': 'equivalent'}
    payloads = {payload['question_id']: payload for payload in fake.prepared}
    assert set(payloads) == set(submissions)
    assert payloads['1']['cited_evidence'] == payloads['10']['cited_evidence'] == []
    assert payloads['11']['prediction_text'] == 'USA'
    assert payloads['11']['predicted_answers'] == ['United States', 'Canada']
    unsupported_row = payloads['2']['cited_evidence'][0]
    assert 'Canada' in unsupported_row['content']
    assert 'United States' not in unsupported_row['content'] + unsupported_row['context']
    assert all(word in unsupported_row['context'] for word in ('Film A', 'Production', 'Title', 'Country'))
    alternative = payloads['4']['cited_evidence'][0]
    assert alternative['source_record_id'] == 'alternative-info' and alternative['source_type'] == 'info'
    assert 'United States' in alternative['content'] and 'Canada' not in alternative['content']
    assert data['gold']['4'] == {} and data['citation_maps']['4'] == {}
    assert [entry['source_record_id'] for entry in payloads['5']['cited_evidence']] == ['table', 'alternative-info']
    whole_table = payloads['7']['cited_evidence'][0]
    assert whole_table['selector']['unit'] == 'whole_table'
    assert 'Canada' in whole_table['content'] and 'United States' in whole_table['content']
    caption = payloads['8']['cited_evidence'][0]
    assert 'United States set' in caption['content'] and 'Country:' not in caption['content']
    assert 'Canada' in payloads['9']['cited_evidence'][0]['content']
    assert 'United States' not in payloads['9']['cited_evidence'][0]['content']

    missing_judge = SupportJudge({})
    with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator', return_value=missing_judge) as make:
        unjudged = await answer_llm.evaluate_answer_llm({'1': prediction('USA', citations=[])}, data,
                                                       out / 'missing-citations-offline')
        assert unjudged['metric'] is None and unjudged['pending_questions'] == 1
        make.assert_not_called()
        missing = await answer_llm.evaluate_answer_llm({'1': prediction('', citations=[])}, data,
                                                      out / 'missing-citations', execute=True)
        assert missing['metric'] == 0 and missing['pending_questions'] == 0
        make.assert_called_once()
        assert len(missing_judge.prepared) == 1
        assert missing_judge.prepared[0]['prediction_text'] == ''
        assert missing_judge.prepared[0]['cited_evidence'] == []
    with patch('naive_rag.config.load_config', side_effect=runtime), patch.object(judge, 'make_generator') as make:
        for invalid in (citation('table', unit='table_row', row_index=100),
                        citation('missing', unit='statement'),
                        citation('alternative-info', unit='infobox_field', field='Country', field_occurrence=9)):
            try:
                await answer_llm.evaluate_answer_llm({'1': prediction('USA', citations=[invalid])}, data,
                                                     out / 'invalid-citation', execute=True)
            except ValueError:
                pass
            else:
                raise AssertionError('Invalid citation must be rejected before model judging')
        make.assert_not_called()


async def check_api(out, data):
    original_client = httpx.AsyncClient
    for protocol in ('openai_responses', 'anthropic_messages'):
        config = {'protocol': protocol, 'model_id': 'fixture-model', 'base_url': 'https://fixture.invalid/v1',
                  'api_key_env': 'HERO_CHECK_API_KEY', 'max_output_tokens': 64}
        config_path = out / (protocol + '.json')
        config_path.write_text(json.dumps(config))
        with patch.dict(os.environ, {'HERO_CHECK_API_KEY': ''}):
            try:
                await answer_llm.evaluate_answer_llm({'1': prediction('USA')}, data, out / (protocol + '-missing-key'),
                    backend='api', runtime_path=config_path, execute=True)
            except ValueError as exc:
                assert 'HERO_CHECK_API_KEY' in str(exc)
            else:
                raise AssertionError('Missing API credentials must fail configuration, not remain pending')
        requests = []

        def handle(request):
            payload = json.loads(request.content)
            requests.append(payload)
            assert request.headers['authorization'] == 'Bearer fixture-secret'
            assert payload['model'] == 'fixture-model'
            if protocol == 'openai_responses':
                assert request.url.path == '/v1/responses' and payload['max_output_tokens'] == 64
                assert payload['tools'] == [] and payload['tool_choice'] == 'none' and payload['store'] is False
                assert len(payload['input']) == 2
                check_api_evidence(json.loads(payload['input'][1]['content']))
                return httpx.Response(200, json={'id': 'response', 'model': 'fixture-model', 'status': 'completed',
                    'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'equivalent'}]}],
                    'usage': {'input_tokens': 17, 'output_tokens': 2, 'total_tokens': 19}})
            assert request.url.path == '/v1/messages' and payload['max_tokens'] == 64
            assert request.headers['anthropic-version'] == '2026-10-21'
            assert isinstance(payload['system'], str) and len(payload['messages']) == 1
            assert payload['messages'][0]['role'] == 'user'
            check_api_evidence(json.loads(payload['messages'][0]['content']))
            return httpx.Response(200, json={'id': 'message', 'model': 'fixture-model', 'stop_reason': 'end_turn',
                'content': [{'type': 'thinking', 'thinking': 'private-thinking'}, {'type': 'text', 'text': 'equivalent'}],
                'usage': {'input_tokens': 10, 'cache_creation_input_tokens': 3, 'cache_read_input_tokens': 4,
                          'output_tokens': 2, 'unrecognized': 'private-usage'}})

        with patch.dict(os.environ, {'HERO_CHECK_API_KEY': 'fixture-secret'}), \
             patch('httpx.AsyncClient', side_effect=lambda **kwargs: original_client(transport=httpx.MockTransport(handle), **kwargs)), \
             patch('naive_rag.config.load_config') as local, patch.object(judge, 'make_generator') as gpu:
            empty = await answer_llm.evaluate_answer_llm({"1": prediction("", status="failed")}, data, out / (protocol + '-zero'),
                backend='api', runtime_path=config_path, execute=True)
            assert empty['metric'] == 0 and not requests
            result = await answer_llm.evaluate_answer_llm({'1': prediction('USA')}, data, out / protocol,
                backend='api', runtime_path=config_path, execute=True)
            assert result['metric'] == 100 and result['pending_questions'] == 0 and len(requests) == 1
            assert result['context']['judge_config']['request_timeout_seconds'] == 60
            assert result['context']['judge_config']['retries'] == 3
            assert result['context']['judge_config']['retry_delay_seconds'] == 5
            cached = await answer_llm.evaluate_answer_llm({'1': prediction('USA')}, data, out / protocol,
                backend='api', runtime_path=config_path, execute=True)
            assert cached['metric'] == 100 and len(requests) == 1
            local.assert_not_called()
            gpu.assert_not_called()
        assert not list((out / protocol).glob('*.jsonl'))
        assert set(result) == {'metric', 'per_question', 'pending_questions', 'context'}
        assert all(set(row) == {'score', 'decision'} for row in result['per_question'].values())
        changed = {**config, 'max_output_tokens': 32}
        config_path.write_text(json.dumps(changed))
        try:
            await answer_llm.evaluate_answer_llm({'1': prediction('USA')}, data, out / protocol,
                backend='api', runtime_path=config_path)
        except ValueError:
            pass
        else:
            raise AssertionError('Changed API parameters must not reuse cache')
        with patch('naive_rag.config.load_config', side_effect=runtime):
            try:
                await answer_llm.evaluate_answer_llm({'1': prediction('USA')}, data, out / protocol)
            except ValueError:
                pass
            else:
                raise AssertionError('Local judge must not reuse API cache')
        config_path.write_text(json.dumps(config))
        invalid_configs = [{**config, 'api_key': 'literal-secret'}, {**config, 'protocol': 'unknown'},
                           {**config, 'model_id': ''}, {**config, 'base_url': 'http://fixture.invalid'},
                           {**config, 'base_url': 'https://user:secret@fixture.invalid/v1'},
                           {**config, 'base_url': 'https://fixture.invalid/v1?key=secret'},
                           {**config, 'api_key_env': 'sk-literal-key'}, {**config, 'max_output_tokens': True}]
        if protocol == 'openai_responses':
            invalid_configs.append({**config, 'max_output_tokens': 1})
        for invalid in invalid_configs:
            bad_path = out / 'bad-api-config.json'
            bad_path.write_text(json.dumps(invalid))
            try:
                answer_llm.api_config(bad_path)
            except ValueError:
                pass
            else:
                raise AssertionError('Invalid API configuration must be rejected')

    config_path = out / 'anthropic_messages.json'
    config = answer_llm.api_config(config_path)
    for status, body in ((529, {'error': {'message': 'provider-detail'}}),
                         (200, {'content': [{'type': 'text', 'text': 'equivalent'}], 'stop_reason': 'max_tokens',
                                'usage': {'input_tokens': 1, 'output_tokens': 1}}),
                         (200, {'content': 'invalid', 'stop_reason': 'end_turn', 'usage': {'input_tokens': 'ignored'}})):
        with patch.dict(os.environ, {'HERO_CHECK_API_KEY': 'fixture-secret'}), \
             patch('httpx.AsyncClient', side_effect=lambda **kwargs: original_client(
                 transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body)), **kwargs)):
            generator = judge.AnthropicGenerator(config)
            try:
                response = await generator.generate([{'role': 'system', 'content': 'judge'},
                                                      {'role': 'user', 'content': 'answer'}], None, 'check')
                assert set(response) == {'final_response_text', 'status'}
                assert body['stop_reason'] == 'max_tokens' and response['status'] == 'failed'
            except judge.GenerationError as error:
                assert (status == 529 and error.retryable) or (status == 200 and str(error) == 'invalid_api_response')
            finally:
                await generator.close()


def check_api_evidence(payload):
    assert payload['prediction_text'] == 'USA' and payload['gold_answer_items'] == ['United States']
    assert payload['predicted_answers'] == []
    evidence = payload['cited_evidence']
    assert len(evidence) == 1 and evidence[0]['source_record_id'] == KG_ID
    assert evidence[0]['selector'] == {'unit': 'statement'}
    assert all(value in evidence[0]['content'] for value in ('Film A', 'United States', 'point in time', '2020'))


asyncio.run(check())
