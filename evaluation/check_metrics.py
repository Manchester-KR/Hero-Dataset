"""Local Python regression checks; run with python -B evaluation/check_metrics.py."""
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation'))

from answer_matcher import answer_text, normalize_text
from score import answer_scores, evaluate, load_assets, validate_submissions
from summarize import summarize


def text_scores(gold, predicted):
    return answer_scores('q', predicted, {'gold': {'q': {'answer_items': [{'label': label} for label in gold]}}})


assert normalize_text('  Foo “Straße”\t A—B  ') == 'foo “strasse” a—b'
assert normalize_text('U.S.A.') == 'u.s.a.'
assert normalize_text('C++') == 'c++'
assert normalize_text('Cafe\u0301') == normalize_text('CAFÉ') == 'café'
assert normalize_text('Ａ') != normalize_text('A')
for left, right in [('1.5', '15'), ('-1', '1'), ('1:2', '12'), ('10²', '102'), ('A—B', 'AB')]:
    assert normalize_text(left) != normalize_text(right)
    assert text_scores([left], [right])['Answer Set EM'] == 0
assert text_scores(['  ALPHA  Beta '], ['alpha\t beta'])['Answer Set EM'] == 1
assert answer_text({'text': 'text', 'label': 'label', 'canonical_id': 'Q30', 'id': 'id'}) == 'text'
assert answer_text({'label': 'label', 'canonical_id': 'Q30'}) == 'label'
assert answer_text({'text': '', 'label': 'fallback'}) == 'fallback'
assert answer_text({'canonical_id': 'Q30', 'id': 'id'}) == 'Q30'
assert answer_text({'id': 'fallback'}) == 'fallback'

scores = text_scores(['Alpha', 'Beta'], ['BETA', 'alpha', 'Alpha', '  ', ''])
assert scores['Answer Set EM'] == 1
assert scores['matches'] == ['alpha', 'beta'] and scores['prediction_count'] == scores['gold_count'] == 2
assert text_scores(['Alpha', 'Beta'], ['Alpha'])['Answer Set EM'] == 0
assert text_scores(['Alpha'], ['Alpha', 'Extra'])['Answer Set EM'] == 0
assert text_scores(['Alpha'], ['', '---'])['Answer Set EM'] == 0
assert text_scores(['---'], [])['Answer Set EM'] == 0
assert text_scores([' '], [])['Answer Set EM'] == 1
assert text_scores(['Alpha'], ['Alpha!'])['Answer Set EM'] == 0
for gold, prediction in [('United States', 'USA'), ('93 minutes', '5580 seconds'), ('1', '01'), ('1', 'one')]:
    scores = text_scores([gold], [prediction])
    assert scores['Answer Set EM'] == 0
scores = text_scores(['United States'], [{'label': 'Canada', 'canonical_id': 'Q30'}])
assert scores['Answer Set EM'] == 0
assert text_scores(['United States'], [{'canonical_id': 'Q30'}])['Answer Set EM'] == 0

assets = {
    'gold': {'q': {'answer_items': [{'label': 'correct'}], 'relevant_segment_ids': ['r1', 'r1', 'r2']}},
    'samples': {'q': {'question': 'Example?'}},
    'context': {'gold_version': 'check'}, 'citation_maps': {'q': {}},
    'segment_eligibility': dict.fromkeys(('r1', 'r2', 'other'), True),
    'records': {rid: ('kb', {}) for rid in ('r1', 'r2', 'other')},
}
row = {'question_id': 'q', 'retrieved_segment_ids': ['other', 'r1'],
       'answers': ['correct'], 'answer_text': 'A complete answer.'}
submissions, errors = validate_submissions([row], assets)
assert not errors
summary, results = evaluate(submissions, assets)
result = results[0]
assert result['Hit@50'] == 1 and result['MRR@50'] == .5
assert result['Precision@50'] == 1 / 50 and result['Recall@50'] == .5
assert result['Answer Set EM'] == 1
assert result['Answer LLM'] is None and summary['metrics']['Answer LLM'] is None
assert summary['status'] == 'scored' and summary['answer_llm_status'] == 'not_evaluated'
assert summary['retrieval_granularity'] == 'data_segment'
assert summary['dataset_version'] == 'custom'
assert summary['metrics']['Precision@50'] == 2 and summary['metrics']['Recall@50'] == 50
assert summary['evaluator_version'] == 'hero-quality-scorer-v17'
assert set(summary['metrics']) == set(summary['supported_metrics']) == {
    'Precision@50', 'Recall@50', 'Hit@50', 'MRR@50', 'Answer Set EM', 'Answer LLM'}
assert 'pending_answer_pairs' not in summary

noise = ['noise' + str(i) for i in range(50)]
later_ranking = noise[:49] + ['r1', 'r2']
assets['segment_eligibility'].update(dict.fromkeys(noise, True))
submissions, errors = validate_submissions([{**row, 'retrieved_segment_ids': later_ranking}], assets)
assert not errors
_, results = evaluate(submissions, assets)
result = results[0]
assert result['MRR@50'] == 1 / 50 and result['Hit@50'] == 1
assert result['Precision@50'] == 1 / 50 and result['Recall@50'] == .5

submissions, errors = validate_submissions([{**row, 'retrieved_segment_ids': noise + ['r1']}], assets)
assert not errors
_, results = evaluate(submissions, assets)
result = results[0]
assert result['Precision@50'] == result['Recall@50'] == 0
assert result['Hit@50'] == result['MRR@50'] == 0

_, [result] = evaluate(submissions, assets, k=100)
assert result['Precision@100'] == 1 / 100 and result['Recall@100'] == .5
assert result['Hit@100'] == 1 and result['MRR@100'] == 1 / 51

# Exercise cutoffs before, at and after the relevant ranks, including a short list.
long_list = [f'item{i}' for i in range(120)] + ['r1', 'r2']
assets['segment_eligibility'].update(dict.fromkeys(long_list, True))
long_rows, errors = validate_submissions([{**row, 'retrieved_segment_ids': long_list}], assets)
assert not errors
for k in (1, 120, 121, 200):
    report, [item] = evaluate(long_rows, assets, k)
    assert report['rank_cutoff'] == k
    assert set(report['metrics']) == set(report['supported_metrics']) == {
        f'Precision@{k}', f'Recall@{k}', f'Hit@{k}', f'MRR@{k}', 'Answer Set EM', 'Answer LLM'}
    hits = int(k >= 121) + int(k >= 122)
    assert item[f'Precision@{k}'] == hits / k and item[f'Recall@{k}'] == hits / 2
    assert item[f'Hit@{k}'] == int(k >= 121)
    assert item[f'MRR@{k}'] == (1 / 121 if k >= 121 else 0)
for k in (0, -1, 1.5, True):
    try:
        evaluate(long_rows, assets, k)
    except ValueError:
        pass
    else:
        raise AssertionError(k)

macro_assets = deepcopy(assets)
macro_assets['gold'] = {
    qid: {'answer_items': [{'label': 'correct'}], 'relevant_segment_ids': relevant}
    for qid, relevant in [('short', ['r1']), ('long', ['r1', 'r2']), ('empty', ['r1', 'r2', 'r3'])]}
macro_assets['samples'] = {qid: {'question': 'Example?'} for qid in macro_assets['gold']}
macro_assets['citation_maps'] = {qid: {} for qid in macro_assets['gold']}
macro_assets['records']['r3'] = ('kb', {})
submissions, errors = validate_submissions([
    {'question_id': 'short', 'retrieved_segment_ids': ['r1']},
    {'question_id': 'long', 'retrieved_segment_ids': ['r1', *noise[:3]]},
    {'question_id': 'empty', 'retrieved_segment_ids': []}], macro_assets)
assert not errors
macro_summary, macro_results = evaluate(submissions, macro_assets)
assert macro_summary['metrics']['Precision@50'] == 100 * (1 / 50 + 1 / 50 + 0) / 3
assert macro_summary['metrics']['Recall@50'] == 50
assert macro_summary['metrics']['Precision@50'] != 100 * 2 / 5
assert macro_summary['metrics']['Recall@50'] != 100 * 2 / 6
assert all(macro_results[2][name] == 0 for name in ('Precision@50', 'Recall@50', 'Hit@50', 'MRR@50'))

for status in ('failed', 'timeout', 'refused'):
    _, results = evaluate({'q': {**row, 'status': status}}, assets)
    result = results[0]
    assert result['MRR@50'] == .5 and result['Hit@50'] == 1
    assert result['Precision@50'] == 1 / 50 and result['Recall@50'] == .5
    assert result['Answer Set EM'] == result['Answer LLM'] == 0
for invalid in ([], [row, row], [{"question_id": "unknown"}]):
    assert validate_submissions(invalid, assets)[1]
try:
    evaluate({}, assets)
except ValueError as exc:
    assert "at least one" in str(exc)
else:
    raise AssertionError("Empty predictions accepted")

subset = {"long": {"answers": ["correct"]}, "short": {"status": "timeout"}}
report, results = evaluate(subset, macro_assets)
assert [r["question_id"] for r in results] == ["long", "short"]
assert report["questions"] == 2 and report["reference_questions"] == 3
assert report["metrics"]["Answer Set EM"] == 50 and report["unsuccessful_questions"] == 1
current_summary, results = evaluate({"q": {"question_id": "q", "answers": []}}, assets)
assert all(results[0][name] == 0 for name in summary["supported_metrics"] if name != "Answer LLM")
assert results[0]["Answer LLM"] is None and current_summary["answer_llm_status"] == "not_evaluated"

for answer_text_value in (None, 1, False, [], {}):
    _, errors = validate_submissions([{**row, 'answer_text': answer_text_value}], assets)
    assert errors and errors[0]['error'] == 'answer_text must be a string'
for answers in ([False], [{'label': 3}], [{'canonical_id': 'invalid'}], [{'text': 'a', 'label': 'b'}]):
    _, errors = validate_submissions([{**row, 'answers': answers}], assets)
    assert errors
for answers in ([], ['', '---'], [{'label': 'wrong', 'canonical_id': 'Q30'}]):
    _, errors = validate_submissions([{**row, 'answers': answers}], assets)
    assert not errors
duplicates, errors = validate_submissions([{**row, 'retrieved_segment_ids': ['other', 'other', 'r1']}], assets)
assert not errors
_, [deduplicated] = evaluate(duplicates, assets, k=2)
assert deduplicated['MRR@2'] == deduplicated['Precision@2'] == .5
citation = {'source_record_id': 'r2', 'selector': {'unit': 'statement'}}
_, errors = validate_submissions([{**row, 'citations': [
    {'source_record_id': 'r1', 'selector': {'unit': 'statement_target', 'target_index': 0}}]}], assets)
assert errors
submissions, errors = validate_submissions([{**row, 'citations': [citation]}], assets)
assert not errors
_, results = evaluate(submissions, assets)
assert results[0]['unconfirmed_citation_keys'] == ['r2']
_, errors = validate_submissions([{**row, 'status': 'failed', 'citations': [{**citation, 'selector': {'unit': 'statement', 'target_index': 99}}]}], assets)
assert errors

full_assets = load_assets()
qa = full_assets['samples']
assert len(qa) == 500 and sum(len(sample['answers']) for sample in qa.values()) == 665
context = full_assets['context']
assert context['retrieval_granularity'] == 'data_segment'
assert context['dataset_version'] == context['data_format_version'] == '1.0.0'
assert context['gold_version'] == 'hero-qa-zenodo-25287996-v1.0.0'
assert sum(full_assets['segment_eligibility'].values()) == 803140
assert sum(len(g['relevant_segment_ids']) for g in full_assets['gold'].values()) == 3075
assert all(item['relevant_segment_ids'] for item in full_assets['gold'].values())
perfect = {qid: {'question_id': qid, 'retrieved_segment_ids': full_assets['gold'][qid]['relevant_segment_ids'],
                 'answers': list(reversed(sample['answers'])) + [sample['answers'][0]]}
           for qid, sample in qa.items()}
submissions, errors = validate_submissions(list(perfect.values()), full_assets)
assert not errors
full_summary, results = evaluate(submissions, full_assets)
assert full_summary['questions'] == 500
assert all(full_summary['metrics'][name] == 100
           for name in ('Hit@50', 'MRR@50', 'Answer Set EM'))
for result in results:
    n = result['gold_segments']
    assert result['Precision@50'] == min(n, 50) / 50
    assert result['Recall@50'] == min(n, 50) / n
assert all(result['Answer Set EM'] == 1 for result in results)
assert full_summary['metrics']['Answer LLM'] is None
assert answer_scores('7435', ['5580 seconds'], full_assets)['Answer Set EM'] == 0

def attempt(status, input_tokens, output_tokens, generation_seconds=None, **fields):
    row = {'status': status, 'input_tokens': input_tokens, 'output_tokens': output_tokens, 'candidate_count': 1, **fields}
    if generation_seconds is not None:
        row['generation_seconds'] = generation_seconds
    return row


traces = [
    {'question_id': '1', 'status': 'completed', 'attempts_complete': True,
     'llm_attempts': [attempt('completed', 12, 8, 2.0, start_perf_s=0, end_perf_s=999),
                      attempt('failed', None, None, 1000.0),
                      attempt('completed', 6, 4, 3.0)]},
    {'question_id': '2', 'status': 'completed', 'attempts_complete': True,
     'llm_attempts': [attempt('completed', 2, 3, 4.0, start_perf_s=10.0, end_perf_s=999)]},
    {'question_id': '3', 'status': 'failed', 'attempts_complete': True,
     'error': 'answer parsing failed', 'llm_attempts': [attempt('completed', 10, 5, 6.0)]},
    {'question_id': '4', 'status': 'failed', 'attempts_complete': True,
     'llm_attempts': [attempt('failed', 9000, 9000, 9000.0)]},
]
original = deepcopy(traces)
efficiency = summarize(traces, ['1', '2', '3', '4'])
assert efficiency['metrics']['LLM Tokens per Question'] == {'input_tokens': 10.0, 'output_tokens': 20 / 3}
assert efficiency['metrics']['LLM Calls per Question'] == 4 / 3
assert efficiency['metrics']['LLM Generation Time per Question'] == 5
assert efficiency['successful_questions'] == efficiency['failed_questions'] == 2
assert efficiency['generation_completed_questions'] == 3
assert all(count == 3 for count in efficiency['complete_question_coverage'].values())
assert efficiency['efficiency_version'] == 'hero-successful-generation-efficiency-v6'
assert efficiency['reporting_scope'] == 'completed_generation_attempts_over_generation_completed_questions'
assert 'End-to-end Latency' not in efficiency['metrics']
assert 'total_tokens' not in json.dumps(efficiency)
assert traces == original
large_run = [{'question_id': str(i), 'status': 'completed', 'attempts_complete': True,
              'llm_attempts': [attempt('completed', 12, 8, 2.0)]} if i < 400 else
             {'question_id': str(i), 'status': 'failed'} for i in range(500)]
large_summary = summarize(large_run, [str(i) for i in range(500)])
partial_summary = summarize(large_run, ['1', '2'])
assert partial_summary['trace_questions'] == partial_summary['questions'] == 2
assert partial_summary['generation_completed_questions'] == 2
assert large_summary['total_questions'] == 500 and large_summary['successful_questions'] == 400
assert large_summary['generation_completed_questions'] == 400
assert large_summary['metrics']['LLM Tokens per Question'] == {'input_tokens': 12, 'output_tokens': 8}
assert large_summary['metrics']['LLM Calls per Question'] == 1
assert large_summary['metrics']['LLM Generation Time per Question'] == 2

# Unknown failed consumption never affects successful-generation averages.
failed_unknown = deepcopy(traces)
failed_unknown[3]['llm_attempts'] = [attempt('timeout', None, None)]
assert summarize(failed_unknown, ['1', '2', '3', '4'])['metrics'] == efficiency['metrics']
assert failed_unknown[0] == original[0]

# Successful consumption is never replaced by zero when unobserved.
unknown_success = deepcopy(traces)
unknown_success[1]['llm_attempts'][0].update(input_tokens=None, output_tokens=None)
unknown = summarize(unknown_success, ['1', '2', '3', '4'])
assert unknown['metrics']['LLM Tokens per Question'] == {'input_tokens': None, 'output_tokens': None}
assert unknown['metrics']['LLM Calls per Question'] == 4 / 3
assert unknown['metrics']['LLM Generation Time per Question'] == 5
partial = deepcopy(unknown_success)
partial[1]['llm_attempts'][0]['total_tokens'] = 5
assert summarize(partial, ['1', '2', '3', '4'])['metrics'] == unknown['metrics']

unknown_postprocessing_failure = deepcopy(traces)
unknown_postprocessing_failure[2]['llm_attempts'][0].update(input_tokens=None, output_tokens=None, generation_seconds=None)
unknown = summarize(unknown_postprocessing_failure, ['1', '2', '3', '4'])
assert all(value is None for value in unknown['metrics']['LLM Tokens per Question'].values())
assert unknown['metrics']['LLM Generation Time per Question'] is None
assert unknown['generation_completed_questions'] == 3 and unknown['metrics']['LLM Calls per Question'] == 4 / 3

unknown_duration = deepcopy(traces)
unknown_duration[1]['llm_attempts'][0]['generation_seconds'] = None
assert summarize(unknown_duration, ['1', '2', '3', '4'])['metrics']['LLM Generation Time per Question'] is None
legacy_duration = deepcopy(traces)
legacy_duration[1]['llm_attempts'][0].pop('generation_seconds')
legacy_duration[1]['timing'] = {'active_seconds': 12345.0}
assert summarize(legacy_duration, ['1', '2', '3', '4'])['metrics']['LLM Generation Time per Question'] is None
assert legacy_duration[1]['timing'] == {'active_seconds': 12345.0}
incomplete_attempts = deepcopy(traces)
incomplete_attempts[1]['attempts_complete'] = False
unknown = summarize(incomplete_attempts, ['1', '2', '3', '4'])
assert all(value is None for value in unknown['metrics']['LLM Tokens per Question'].values())
assert unknown['metrics']['LLM Calls per Question'] is unknown['metrics']['LLM Generation Time per Question'] is None
postprocessing_failure = summarize([traces[2]], ['3'])
assert postprocessing_failure['successful_questions'] == 0 and postprocessing_failure['generation_completed_questions'] == 1
assert postprocessing_failure['metrics']['LLM Tokens per Question'] == {'input_tokens': 10, 'output_tokens': 5}
assert postprocessing_failure['metrics']['LLM Calls per Question'] == 1
assert postprocessing_failure['metrics']['LLM Generation Time per Question'] == 6

zero_generation = summarize([traces[3]], ['4'])
assert zero_generation['generation_completed_questions'] == 0
assert all(value is None for value in zero_generation['metrics']['LLM Tokens per Question'].values())
assert zero_generation['metrics']['LLM Calls per Question'] is zero_generation['metrics']['LLM Generation Time per Question'] is None

without_attempts = {'question_id': '5', 'status': 'completed', 'attempts_complete': True, 'llm_attempts': []}
empty = summarize([without_attempts], ['5'])
assert empty['successful_questions'] == 1 and empty['generation_completed_questions'] == 0
assert empty['metrics'] == zero_generation['metrics']
mixed = summarize([traces[1], without_attempts], ['2', '5'])
assert mixed['successful_questions'] == 2 and mixed['generation_completed_questions'] == 1
assert mixed['metrics']['LLM Calls per Question'] == 1 and mixed['metrics']['LLM Generation Time per Question'] == 4

for incomplete in (traces[:2], [{key: value for key, value in traces[0].items() if key != 'status'}, *traces[1:]]):
    unknown = summarize(incomplete, ['1', '2', '3', '4'])
    assert all(value is None for value in unknown['metrics']['LLM Tokens per Question'].values())
    assert unknown['metrics']['LLM Calls per Question'] is unknown['metrics']['LLM Generation Time per Question'] is None

print('PASS: shared top-K macro Precision/Recall/Hit/MRR, strict answer sets, all 500 QA answers, citations, and successful-generation efficiency.')
