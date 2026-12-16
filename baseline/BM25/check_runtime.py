"""Offline checks for FiD usage accounting and shared run evaluation; no model loading."""
import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import torch
from transformers import BatchEncoding

from reader import FiDReader
import reader

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'evaluation'), str(ROOT / 'baseline/naive_rag/src')]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def check_reader():
    class Tokenizer:
        def __call__(self, passages, **kwargs):
            if not kwargs['truncation']:
                return {'input_ids': [[7, 8, 9, 10, 11], [7, 8]]}
            return BatchEncoding({'input_ids': torch.tensor([[7, 8, 9, 10], [7, 8, 0, 0]]),
                                  'attention_mask': torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])})

        def decode(self, ids, **kwargs):
            assert ids.tolist() == [0, 9, 8, 1]
            return ' value '

    class Model:
        def encoder(self, **kwargs):
            assert kwargs['input_ids'].shape == (1, 4)
            return SimpleNamespace(last_hidden_state=torch.zeros(1, 4, 2))

        def generate(self, **kwargs):
            assert kwargs['encoder_outputs'].last_hidden_state.shape == (1, 8, 2)
            assert kwargs['attention_mask'].shape == (1, 8)
            assert (kwargs['do_sample'], kwargs['num_beams'], kwargs['max_length']) == (False, 1, 50)
            return torch.tensor([[0, 9, 8, 1]])

    generator = FiDReader.__new__(FiDReader)
    generator.device = torch.device('cpu')
    generator.tokenizer, generator.model = Tokenizer(), Model()
    generator.max_input_tokens, generator.encoder_batch_size = 4, 1
    with patch.object(reader, 'perf_counter', side_effect=[10.0, 12.0, 12.25]):
        text, info = generator.generate('Which?', [SimpleNamespace(title='Title', text='Text')] * 2)
    assert text == 'value'
    assert (info['input_tokens'], info['output_tokens'], info['calls']) == (6, 3, 1)
    assert (info['model_compute_seconds'], info['detokenization_seconds'], info['generation_seconds']) == (2.0, .25, 2.25)
    assert (info['encoded_evidence_count'], info['truncated_evidence_count']) == (2, 1)


def check_runs():
    class Retriever:
        evidences = [SimpleNamespace(record_id='table', unit_id='table#row=0')]

        def __init__(self, path):
            pass

        def retrieve(self, question, k):
            return [(e, 1.0) for e in self.evidences[:k]]

        def units(self, evidences):
            return iter(())

    class Generator:
        calls = 0

        def __init__(self, *args):
            pass

        def generate(self, question, evidences):
            self.__class__.calls += 1
            return 'value', {'input_tokens': 12, 'output_tokens': 3,
                             'calls': 1, 'generation_seconds': .25}

    stubs = {'retrieval': SimpleNamespace(BM25Retriever=Retriever),
             'answers': SimpleNamespace(answer_for_hero=lambda *args: ('value', 'fixture')),
             'reader': SimpleNamespace(FiDReader=Generator)}
    with patch.dict(sys.modules, stubs):
        baseline = module('bm25_run_check', ROOT / 'baseline/BM25/run.py')
    evaluation = module('evaluation_run_check', ROOT / 'evaluation/run.py')
    from score import read_jsonl
    with tempfile.TemporaryDirectory(prefix='hero-bm25-check-') as temporary:
        directory = Path(temporary)
        questions = {str(i): {'question_id': str(i), 'question': 'Which?',
                             'answers': [{'label': 'value'}]} for i in range(500)}
        qa = directory / 'qa_pairs.jsonl'
        qa.write_text(''.join(json.dumps(row) + '\n' for row in questions.values()))
        args = argparse.Namespace(k=100, max_input_tokens=200, records=directory / 'unused-records',
                                  questions=qa, checkpoint=directory / 'unused-checkpoint', tokenizer='fixture',
                                  run_dir=directory / 'full', device='cpu', encoder_batch_size=16,
                                  question_id=None, retrieval_only=False)
        with patch.dict(sys.modules, stubs), patch.object(baseline, 'arguments', return_value=args):
            baseline.main()
        manifest = json.loads((args.run_dir / 'run_manifest.json').read_text())
        efficiency = json.loads((args.run_dir / 'efficiency.json').read_text())
        assert manifest['question_order'] == list(questions) and manifest['scope'] == "submitted_question_ids"
        assert manifest['config']['paths']['data_root'] == str(directory)
        assert len(read_jsonl(args.run_dir / 'trace.jsonl')) == Generator.calls == 500
        assert efficiency['generation_completed_questions'] == 500
        assert efficiency['metrics'] == {'LLM Tokens per Question': {'input_tokens': 12, 'output_tokens': 3},
                                          'LLM Calls per Question': 1, 'LLM Generation Time per Question': .25}
        assets = {'samples': questions, 'segment_eligibility': {'table#row=0': True},
                  'records': {'table': ('table', {'rows': []})},
                  'context': {'gold_version': 'fixture'}, 'citation_maps': {qid: {} for qid in questions},
                  'gold': {qid: {'relevant_segment_ids': ['table#row=0'], 'answer_items': [{'label': 'value'}]}
                           for qid in questions}}
        llm = {'metric': None, 'pending_questions': 500, 'context': {},
               'per_question': {qid: {'score': None, 'decision': 'pending'} for qid in questions}}
        with patch.object(evaluation, 'load_assets', return_value=assets), \
             patch('answer_llm.evaluate_answer_llm', AsyncMock(return_value=llm)):
            quality = asyncio.run(evaluation.evaluate_run(args.run_dir))
            alternate = asyncio.run(evaluation.evaluate_run(args.run_dir, k=150))
            assert alternate['metrics']['Hit@150'] == 100
            assert (args.run_dir / 'metrics_k150/summary.json').exists()
            assert (args.run_dir / 'metrics/summary.json').exists()
        assert quality['retrieval_granularity'] == 'data_segment'
        assert quality['received_questions'] == 500 and quality['metrics']['Answer Set EM'] == 100
        assert json.loads((args.run_dir / 'efficiency.json').read_text()) == efficiency

        args.k = 125
        Retriever.evidences = [SimpleNamespace(record_id=str(i), unit_id=str(i)) for i in range(125)]
        args.run_dir, args.question_id, args.retrieval_only = directory / 'retrieval-only', ['0'], True
        with patch.dict(sys.modules, stubs), patch.object(baseline, 'arguments', return_value=args):
            baseline.main()
        assert Generator.calls == 500
        assert len(read_jsonl(args.run_dir / 'predictions.jsonl')[0]['retrieved_segment_ids']) == 125
        trace = read_jsonl(args.run_dir / 'trace.jsonl')
        assert len(trace) == 1 and trace[0]['llm_attempts'] == []
        assets['segment_eligibility'].update({str(i): True for i in range(125)})
        assets["records"].update({str(i): ("table", {}) for i in range(125)})
        with patch.object(evaluation, "load_assets", return_value=assets), \
             patch("answer_llm.evaluate_answer_llm", AsyncMock(return_value=llm)):
            subset = asyncio.run(evaluation.evaluate_run(args.run_dir))
        assert subset["questions"] == 1 and subset["status"] == "scored"
        efficiency = json.loads((args.run_dir / 'efficiency.json').read_text())
        assert efficiency['generation_completed_questions'] == 0
        assert all(value is None for value in efficiency['metrics']['LLM Tokens per Question'].values())
        assert efficiency['metrics']['LLM Calls per Question'] is None
        assert efficiency['metrics']['LLM Generation Time per Question'] is None


if __name__ == '__main__':
    check_reader()
    check_runs()
    print('PASS: FiD generated-token counts, unchanged timing, full-run shared evaluation, and retrieval-only efficiency')
