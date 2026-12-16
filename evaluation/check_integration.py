"""Offline checks for strict scoring and AE-Match across the CLI and baseline."""
import asyncio
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'evaluation'), str(ROOT / 'baseline/naive_rag/src')]
from ae_match import judge
import run
import score
from naive_rag import __main__ as naive_rag_main

assets = {'segment_eligibility': {'r#row=0': True, 'r#row=1': True},
          'context': {'gold_version': score.GOLD_VERSION, 'evaluator_version': score.VERSION},
          'gold': {'9': {'answer_items': [{'label': 'United States'}], 'relevant_segment_ids': ['r#row=0']},
                   '7435': {'answer_items': [{'label': '93 minutes'}], 'relevant_segment_ids': ['r#row=1']}},
          'samples': {'9': {'question': 'Which country?', 'answers': [{'id': 'Q30', 'label': 'United States'}]},
                      '7435': {'question': 'How long?', 'answers': [{'id': '', 'label': '93 minutes'}]}},
          'records': {'r': ('table', {'source': 'table', 'evidence_id': 'r', 'page_title': 'Film A',
              'header': [['Attribute', 'Value']], 'rows': [
                  [{'text': 'Country'}, {'text': 'United States'}],
                  [{'text': 'Running time'}, {'text': '93 minutes'}]]})},
          'citation_maps': {'9': {}, '7435': {}}}
rows = [{'question_id': '9', 'answers': ['USA'], 'answer_text': 'The United States.', 'retrieved_segment_ids': ['r#row=0'],
         'citations': [{'source_record_id': 'r', 'selector': {'unit': 'table_row', 'row_index': 0}}]},
        {'question_id': '7435', 'answers': ['5580 seconds'], 'answer_text': '5580 seconds', 'retrieved_segment_ids': ['r#row=0'],
         'citations': [{'source_record_id': 'r', 'selector': {'unit': 'table_row', 'row_index': 1}}]}]


async def check():
    with tempfile.TemporaryDirectory(prefix='hero-strict-evaluation-check-') as directory:
        directory = Path(directory)
        predictions = directory / 'predictions.jsonl'
        predictions.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        # Removed answer-pair caches must never affect the strict text scores.
        (directory / 'judge_cache.json').write_text('obsolete invalid cache')
        with patch.object(run, 'load_assets', return_value=assets), patch.object(judge, 'make_generator') as make:
            result = await run.evaluate_predictions(predictions, directory / 'offline')
            assert result['metrics']['Answer Set EM'] == 0
            assert result['metrics']['Precision@50'] == 1 and result['metrics']['Recall@50'] == 50
            assert result['metrics']['Hit@50'] == result['metrics']['MRR@50'] == 50
            assert set(result['metrics']) == set(score.METRICS)
            assert result['metrics']['AE-Match'] is None
            assert result['ae_match_status'] == 'not_evaluated' and result['status'] == 'scored'
            with patch.object(sys, 'argv', ['run.py', '--predictions', str(predictions),
                                           '--output-dir', str(directory / 'custom'), '--k', '7']), redirect_stdout(io.StringIO()):
                assert await run.main_async() == 0
            custom = json.loads((directory / 'custom/summary.json').read_text())
            assert custom['metrics']['Precision@7'] == 100 * (1 / 7) / 2
            assert custom['metrics']['Recall@7'] == 50
            assert custom['metrics']['Hit@7'] == custom['metrics']['MRR@7'] == 50
            assert json.loads((directory / 'custom/run_manifest.json').read_text())['rank_cutoff'] == 7
            try:
                await run.evaluate_predictions(predictions, directory / 'custom', k=8)
            except ValueError as exc:
                assert 'rank cutoff' in str(exc)
            else:
                raise AssertionError('overwrote another cutoff')
            make.assert_not_called()
        assert not any((directory / 'offline' / name).exists() for name in
                       ['pending_answer_pairs.jsonl', 'judgments.template.json', 'judgments.used.json'])
        assert 'judge_config' not in json.loads((directory / 'offline/run_manifest.json').read_text())
        runtime = directory / 'runtime.yml'
        runtime.write_text('paths: {}\nexecution: {generation_concurrency: 1}\n')
        with patch.object(run, 'load_assets', return_value=assets), patch.object(judge, 'make_generator') as make:
            with patch.object(sys, 'argv', ['run.py', '--predictions', str(predictions), '--output-dir', str(directory / 'offline'),
                                            '--ae-match', '--ae-match-config', str(runtime)]), redirect_stdout(io.StringIO()):
                assert await run.main_async() == 0
            assert score.read_json(directory / 'offline/summary.json')['metrics']['AE-Match'] == 0
            make.assert_not_called()
            original_outputs = {path.name: path.read_bytes() for path in (directory / 'offline').iterdir()}
            other_predictions = directory / 'other-predictions.jsonl'
            other_predictions.write_bytes(predictions.read_bytes())
            changed_assets = deepcopy(assets)
            changed_assets['context']['data_fingerprint'] = 'different-data'
            unrelated = directory / 'unrelated'
            unrelated.mkdir()
            (unrelated / 'summary.json').write_text('unrelated output')
            for source, output, data in ((other_predictions, directory / 'offline', assets),
                                         (predictions, directory / 'offline', changed_assets),
                                         (predictions, unrelated, assets)):
                with patch.object(run, 'load_assets', return_value=data):
                    try:
                        await run.evaluate_predictions(source, output)
                    except ValueError as exc:
                        assert 'output directory' in str(exc)
                    else:
                        raise AssertionError('Existing output directories require matching input and data bindings')
            assert original_outputs == {path.name: path.read_bytes() for path in (directory / 'offline').iterdir()}
            assert (unrelated / 'summary.json').read_text() == 'unrelated output'
            (directory / 'run_manifest.json').write_text(json.dumps({'question_order': ["9", "7435", "unused"],
                'scope': 'full', 'config': {'paths': {'data_root': 'fixture'}}}))
            (directory / 'trace.jsonl').write_text('')
            with patch.object(sys, 'argv', ['run.py', '--run-dir', str(directory), '--ae-match',
                                            '--ae-match-config', str(runtime)]), redirect_stdout(io.StringIO()):
                assert await run.main_async() == 0
            make.assert_not_called()
        assert score.read_json(directory / 'efficiency.json')['questions'] == 2
        exact = deepcopy(rows)
        exact[0]['answers'] = ['United States']
        exact[1]['answers'] = ['93 minutes']
        exact[1]['citations'][0]['selector']['row_index'] = 0
        score.write_jsonl(predictions, exact)
        generator = AsyncMock()
        generator.prepare = lambda messages: json.loads(messages[1]['content'])
        generator.generate.side_effect = [
            {'status': 'completed', 'final_response_text': label}
            for label in ('true', 'invalid', 'invalid', 'false')]
        with patch.object(run, 'load_assets', return_value=assets), patch('ae_match.verify_files'), \
             patch.object(judge, 'make_generator', return_value=generator), \
             patch.object(sys, 'argv', ['run.py', '--run-dir', str(directory), '--ae-match',
                                        '--ae-match-config', str(runtime)]), redirect_stdout(io.StringIO()):
            assert await run.main_async() == 3
            pending = score.read_json(directory / 'metrics/summary.json')
            assert pending['status'] == 'pending_ae_match' and pending['metrics']['AE-Match'] is None
            assert pending['pending_ae_match_questions'] == 1
            assert await run.main_async() == 0
        final = score.read_json(directory / 'metrics/summary.json')
        assert final['metrics']['Answer Set EM'] == 100 and final['metrics']['AE-Match'] == 50
        assert final['ae_match_status'] == 'scored' and generator.generate.await_count == 4
        for call in generator.generate.await_args_list:
            body = call.args[0]
            assert set(body) == {'question', 'question_id', 'predicted_answers', 'cited_evidence'}
            assert '93 minutes' not in body['cited_evidence'][0]['content']
        generator.close.assert_awaited()
        with patch.object(naive_rag_main, 'load_config', return_value={'generation': {}, 'runtime_config': 'runtime.yml'}), patch.dict(sys.modules, {'naive_rag.runner': SimpleNamespace(run_experiment=AsyncMock(return_value=directory))}), patch.object(run, 'evaluate_run', new_callable=AsyncMock, return_value={'status': 'scored'}) as evaluate_run, redirect_stdout(io.StringIO()):
            assert await asyncio.to_thread(naive_rag_main.main, ['run', '--method', 'naive_rag', '--rank-k', '11', '--ae-match-config', str(runtime)]) == 0
            assert evaluate_run.call_args.kwargs['k'] == 11
            assert evaluate_run.call_args.kwargs['ae_match_runtime'] == runtime
            assert evaluate_run.call_args.kwargs['ae_match'] is True
        print('PASS: strict Answer Set EM, AE-Match, pending decisions and baseline integration.')


async def check_generation_trace():
    from naive_rag import runner

    class Clock:
        now = 0.0
        def read(self):
            return self.now
        def advance(self, seconds):
            self.now += seconds

    clock = Clock()
    class LoggedJournal(runner.Journal):
        def append(self, event):
            super().append(event)
            clock.advance(100)  # Disk logging must not enter generation time.

    class Generator:
        identity = {'model': 'fixture', 'revision': 'fixed', 'version': 'fixture'}
        last_usage = {}
        calls = 0
        def prepare(self, messages):
            clock.advance(10)
            return [1, 2, 3]
        async def generate(self, prepared, seed, request_id):
            self.calls += 1
            if request_id.endswith('/1/0'):
                clock.advance(7)
                raise runner.GenerationError('temporary', retryable=True,
                    usage={'input_tokens': 10, 'output_tokens': 3, 'total_tokens': 13})
            clock.advance(2)
            return {'status': 'completed', 'final_response_text': (
                '{"answers":["correct"],"citations":["E1"]}' if '/1/' in request_id else 'invalid JSON'),
                'usage': {'input_tokens': 20, 'output_tokens': 5, 'total_tokens': 25}, 'metadata': {},
                'generation_seconds': 1.5}

    def retrieve(*args):
        clock.advance(30)
        return {'retrieved_segment_ids': ['r#row=0'], 'context_record_ids': ['r'], 'top_chunks': []}
    def context(*args):
        clock.advance(20)
        return 'evidence', {'E1': {'source_record_id': 'r', 'selector': {}}}
    def messages(*args, **kwargs):
        clock.advance(15)
        return []
    original_parse = runner.parse_answer
    def parse(*args):
        clock.advance(25)
        return original_parse(*args)
    async def sleep(_):
        clock.advance(50)

    config = {'execution': {'run_seed': 0}, 'retrieval': {'chunk_k': 5},
              'generation': {'backend': 'llama_cpp', 'retries': 1, 'retry_delay_seconds': 5,
                             'request_timeout_seconds': 1}, 'prompt_dir': 'fixture'}
    with tempfile.TemporaryDirectory(prefix='hero-generation-trace-check-') as directory:
        directory = Path(directory)
        (directory / 'logs').mkdir()
        journal = LoggedJournal(directory / 'logs/attempts.jsonl')
        generator = Generator()
        with patch.object(runner, 'retrieve', side_effect=retrieve), patch.object(runner, 'build_context', side_effect=context), patch.object(runner, 'build_messages', side_effect=messages), patch.object(runner, 'parse_answer', side_effect=parse), patch.object(runner.time, 'perf_counter', side_effect=clock.read), patch.object(runner.asyncio, 'sleep', side_effect=sleep), redirect_stdout(io.StringIO()):
            await runner.run_questions(config, [('1', 'question'), ('2', 'question')], directory,
                                       journal, None, None, None, generator, 'fixture')
        traces = [json.loads(line) for line in (directory / 'trace.jsonl').read_text().splitlines()]
        assert [row['status'] for row in traces] == ['completed', 'failed']
        assert all(row['trace_version'] == 'naive-rag-trace-v2' and 'timing' not in row for row in traces)
        assert [attempt['generation_seconds'] for attempt in traces[0]['llm_attempts']] == [7, 1.5]
        assert traces[0]['llm_attempts'][0]['input_tokens'] == 10
        assert traces[0]['llm_attempts'][0]['output_tokens'] == 3
        assert traces[1]['llm_attempts'][0]['status'] == 'completed'
        result = run.summarize(traces, ['1', '2'])
        assert result['successful_questions'] == 1 and result['failed_questions'] == 1
        assert result['generation_completed_questions'] == 2
        assert result['known_subtotals']['calls'] == 2
        assert result['complete_question_coverage']['seconds'] == 2
        assert result['metrics']['LLM Calls per Question'] == 1
        assert result['metrics']['LLM Generation Time per Question'] == 1.5
        assert result['metrics']['LLM Tokens per Question'] == {'input_tokens': 20, 'output_tokens': 5}
        events = [json.loads(line) for line in (directory / 'logs/attempts.jsonl').read_text().splitlines()]
        def all_keys(value):
            if isinstance(value, dict):
                return set(value) | set().union(*(all_keys(item) for item in value.values()), set())
            if isinstance(value, list):
                return set().union(*(all_keys(item) for item in value), set())
            return set()
        assert not all_keys(events) & {'elapsed_seconds', 'timing', 'seconds', 'start_perf_s', 'end_perf_s', 'startup_seconds', 'retry_wait_seconds'}
        calls = generator.calls
        restored = runner.Journal(directory / 'logs/attempts.jsonl')
        await runner.run_questions(config, [('1', 'question'), ('2', 'question')], directory,
                                   restored, None, None, None, generator, 'fixture')
        assert generator.calls == calls
        print('PASS: generation timing excludes retrieval/preparation/logging/retry waits; completed generations survive final parsing failure; failed attempts are excluded; resume skips committed questions.')


def check_ranking_depth():
    from naive_rag.retrieval import retrieve
    hits = [({'source_record_id': str(i), 'chunk_id': i, 'coverage': [{'unit_id': str(i)}]}, 1.0) for i in range(125)]
    embedder = SimpleNamespace(encode=lambda *a, **kw: None)
    index = SimpleNamespace(search=lambda vector: hits)
    result = retrieve('question', embedder, index, 5)
    assert result['context_record_ids'] == result['retrieved_segment_ids'] == ['0', '1', '2', '3', '4']


check_ranking_depth()
asyncio.run(check())
asyncio.run(check_generation_trace())
