"""Check that the current workflow never sends source answers to the model."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_annotation as runner
from corpus_mcp import TOOLS


class QuestionOnlyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.question = {'question_id': '1', 'question': 'Who directed the target film?', 'domain': 'movies'}
        self.raw = {**self.question, 'answer_text': 'PRIVATE_OLD_TEXT',
                    'answers': [{'id': 'Q999', 'label': 'PRIVATE_OLD_LABEL'}],
                    'entities': [{'id': 'Q998', 'label': 'PRIVATE_OLD_ENTITY'}],
                    'answer_src': 'PRIVATE_OLD_SOURCE'}
        self.ref = 'kb-record:1#target=0'
        self.unit = {'source': 'kb', 'ref': self.ref, 'raw': {'value': 'Director A'},
                     'context': {'page_title': 'Target film'}, 'locator': {'target': 0}}
        self.trace = [
            {'tool': 'search_corpus', 'arguments': {'source': 'all'}, 'is_error': False},
            {'tool': 'read_evidence', 'arguments': {'ref': self.ref}, 'is_error': False,
             'result': self.unit}]
        self.annotation = {
            'question_id': '1', 'decision': 'retain', 'reason_code': 'valid',
            'reason': 'The director is supported by the cited fact.',
            'question': self.question['question'],
            'answers': ['Director A'], 'evidence': [{'ref': self.ref, 'support': 'Names the film director.'}],
            'proof_branches': [{'answer_indices': [0], 'steps': [
                {'step_id': 's1', 'fact': 'The target film was directed by Director A.',
                 'or_options': [[self.ref]]}]}],
            'search_review': [{'source': source, 'summary': 'Checked the target relationship.',
                               'conflict_found': False} for source in ('kb', 'table', 'info')]}
        self.corpus = type('FixtureCorpus', (), {
            'read_evidence': lambda _, ref: copy.deepcopy(self.unit)})()

    def tearDown(self):
        self.temp.cleanup()

    def test_input_is_independent_of_all_old_answer_fields(self):
        self.assertEqual(runner.input_for(self.raw), self.question)
        changed = {**self.raw, 'answer_text': 'DIFFERENT', 'answers': [], 'entities': []}
        self.assertEqual(runner.input_for(changed), runner.input_for(self.question))
        for key in runner.INPUT_FIELDS:
            bad = dict(self.question)
            bad.pop(key)
            with self.assertRaises(ValueError):
                runner.input_for(bad)

    def test_prompt_and_tool_descriptions_have_no_answer_hints(self):
        prompt = runner.prompt_for(self.raw)
        supplied = json.loads(prompt.split('<input>\n', 1)[1].rsplit('\n</input>', 1)[0])
        self.assertEqual(supplied, self.question)
        for token in ('PRIVATE_OLD', 'answer_text', 'original_answer_checks', 'original answer'):
            self.assertNotIn(token, prompt)
        self.assertNotIn('original entity hints', json.dumps(TOOLS))
        self.assertEqual(runner.SOURCE_TEMPLATE.read_text().count('{{INPUT_JSON}}'), 1)

    def test_json_and_jsonl_inputs_project_to_three_fields(self):
        for name, text in [('questions.json', json.dumps([self.raw])),
                           ('questions.jsonl', json.dumps(self.raw) + '\n')]:
            path = self.directory / name
            path.write_text(text)
            self.assertEqual(runner.load_questions(path), [self.question])
        path.write_text(json.dumps(self.raw) + '\n' + json.dumps(self.raw))
        with self.assertRaises(ValueError):
            runner.load_questions(path)

    def test_new_output_needs_no_original_answer_check(self):
        actual = runner.validate_annotation(self.annotation, self.question, self.corpus, self.trace)
        self.assertEqual(actual['evidence'][0]['raw'], self.unit['raw'])
        self.assertNotIn('original_answer_checks', actual)
        bad = {**self.annotation, 'original_answer_checks': {}}
        with self.assertRaises(ValueError):
            runner.validate_annotation(bad, self.question, self.corpus, self.trace)

    def test_evidence_and_proof_checks_still_apply(self):
        for mutation in ('unread', 'missing proof', 'changed evidence'):
            bad = copy.deepcopy(self.annotation)
            trace = copy.deepcopy(self.trace)
            if mutation == 'unread':
                trace.pop()
            elif mutation == 'missing proof':
                bad['proof_branches'] = []
            else:
                trace[-1]['result']['raw'] = {'value': 'Other person'}
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                runner.validate_annotation(bad, self.question, self.corpus, trace)

    def test_question_must_remain_an_exact_copy(self):
        for value in ('Who was the main director?',
                      {'text': self.question['question'], 'modified': False, 'reason': ''}):
            bad = {**self.annotation, 'question': value}
            with self.subTest(value=value), self.assertRaises(ValueError):
                runner.validate_annotation(bad, self.question, self.corpus, self.trace)

    def test_evidence_gaps_preserve_partial_facts_without_grading_the_question(self):
        self.unit['raw'] = {'subject': 'Target film', 'year': 1995}
        partial = copy.deepcopy(self.annotation)
        partial.update(decision='review', reason_code='insufficient_evidence', answers=[],
                       reason='The film is identified, but its director is not supported.')
        partial['evidence'][0]['support'] = 'Identifies the target film and its year.'
        partial['proof_branches'][0]['answer_indices'] = []
        partial['proof_branches'][0]['steps'][0]['fact'] = 'The target is the 1995 film.'
        accepted = runner.validate_annotation(partial, self.question, self.corpus, self.trace)
        self.assertEqual(accepted['answers'], [])
        self.assertEqual(accepted['proof_branches'][0]['answer_indices'], [])
        empty = {**partial, 'evidence': [], 'proof_branches': []}
        self.assertEqual(runner.validate_annotation(empty, self.question, self.corpus,
                                                   self.trace)['decision'], 'review')
        with self.assertRaises(ValueError):
            runner.validate_annotation({**empty, 'answers': ['Director A']},
                                       self.question, self.corpus, self.trace)
        for code in ('entity_unresolved', 'ambiguous_question', 'valid'):
            with self.subTest(code=code), self.assertRaises(ValueError):
                runner.validate_annotation({**partial, 'reason_code': code},
                                           self.question, self.corpus, self.trace)

    def test_conflict_decision_requires_matching_flags_and_preserved_evidence(self):
        self.unit['raw'] = {'subject': 'Target film', 'director': 'Director A', 'only': True}
        other = copy.deepcopy(self.unit)
        other.update(ref='kb-record:1#target=1', locator={'target': 1})
        other['raw'] = {'subject': 'Target film', 'director': 'Director B'}
        trace = copy.deepcopy(self.trace) + [
            {'tool': 'read_evidence', 'arguments': {'ref': other['ref']},
             'is_error': False, 'result': other}]
        units = {self.ref: self.unit, other['ref']: other}
        corpus = type('ConflictCorpus', (), {
            'read_evidence': lambda _, ref: copy.deepcopy(units[ref])})()
        conflict = copy.deepcopy(self.annotation)
        conflict.update(decision='discard', reason_code='evidence_conflict', answers=[],
                        proof_branches=[], reason='Only A conflicts with B also directing the same film.')
        conflict['evidence'][0]['support'] = 'States that only Director A directed the film.'
        conflict['evidence'].append({'ref': other['ref'], 'support': 'Also names Director B as director.'})
        conflict['search_review'][0]['conflict_found'] = True
        accepted = runner.validate_annotation(conflict, self.question, corpus, trace)
        self.assertEqual(len(accepted['evidence']), 2)
        for mutation in ('retain', 'no conflict flag', 'no evidence'):
            bad = copy.deepcopy(conflict)
            if mutation == 'retain':
                bad.update(decision='retain', reason_code='valid')
            elif mutation == 'no conflict flag':
                bad['search_review'][0]['conflict_found'] = False
            else:
                bad['evidence'] = []
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                runner.validate_annotation(bad, self.question, corpus, trace)

    def test_preparation_saves_only_clean_inputs_and_protects_history(self):
        output = self.directory / 'new-run'
        runner.prepare_run([self.raw], output)
        self.assertEqual(json.loads((output / 'inputs.json').read_text()), [self.question])
        self.assertNotIn('PRIVATE_OLD', '\n'.join(p.read_text() for p in output.iterdir()))
        runner.prepare_run([self.question], output)
        with self.assertRaises(ValueError):
            runner.prepare_run([{**self.question, 'question': 'Changed question?'}], output)
        old = self.directory / 'old-run'
        old.mkdir()
        saved = old / 'results.json'
        saved.write_text('historical output')
        with self.assertRaises(ValueError):
            runner.prepare_run([self.question], old)
        self.assertEqual(saved.read_text(), 'historical output')

    def test_retry_engine_receives_and_saves_only_clean_input(self):
        output = self.directory / 'run'
        def invoke(prompt, attempt, *args):
            self.assertNotIn('PRIVATE_OLD', prompt)
            (attempt / 'response.json').write_text(json.dumps(self.annotation))
            (attempt / 'tools.jsonl').write_text(
                '\n'.join(json.dumps(event) for event in self.trace))
        result = runner.run_one(self.raw, output, self.corpus, invoke=invoke)
        self.assertEqual(result['execution_status'], 'completed')
        self.assertEqual(result['input'], self.question)
        attempt = Path(result['attempt_path'])
        self.assertEqual(json.loads((attempt / 'input.json').read_text()), self.question)
        self.assertNotIn('PRIVATE_OLD', (attempt / 'prompt.txt').read_text())

    def test_invocation_keeps_model_settings_without_a_model_call(self):
        attempt = self.directory / 'attempt'
        attempt.mkdir()
        prompt = runner.prompt_for(self.raw)
        with patch.object(runner.subprocess, 'Popen') as popen:
            process = popen.return_value
            process.returncode = 0
            process.communicate.side_effect = lambda *args, **kwargs: (
                attempt / 'response.json').write_text(json.dumps(self.annotation))
            runner.invoke(prompt, attempt, 10, 'codex', runner.MODEL)
            command = popen.call_args.args[0]
            self.assertEqual(command[command.index('--model') + 1], runner.MODEL)
            self.assertIn('model_reasoning_effort=' + json.dumps(runner.EFFORT), command)
            self.assertEqual(command[command.index('--output-schema') + 1], str(runner.SCHEMA))
            supplied = process.communicate.call_args.args[0]
            self.assertEqual(supplied, prompt)


if __name__ == '__main__':
    unittest.main()
