"""Regression checks for question-specific coverage and global source flags."""
from pathlib import Path
import tempfile
import unittest

from run_screening import project, render, main, atomic_json, covered_by_gold, load_json, summarize


class ScreeningTests(unittest.TestCase):
    def test_field_identity(self):
        field = dict(unit='infobox_field', field='Director', field_occurrence=1)
        known = {('box', 'infobox_field', 'Director', 0)}
        self.assertFalse(covered_by_gold(known, 'box', field))
        self.assertTrue(covered_by_gold({('kg', 'statement')}, 'kg', {'unit': 'statement'}))

    def test_only_new_links_reach_humans(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            atomic_json(run / 'snapshot/gold.json', {
                '1': [['table', 'whole_table']], '2': [['table', 'table_row', 0]]})
            questions = [{'question_id': q, 'question': 'Question', 'gold_answers': ['A']}
                         for q in ('1', '2')]
            findings = []
            for rid, row in [('table', 0), ('table', 1)]:
                locator = dict(record_uid=rid, row_index=row)
                findings.append(dict(source_record_id=rid, ref=f'{rid}#row={row}',
                                     kind='useful_partial', fact='fact', support='link',
                                     evidence=dict(source='table', locator=locator)))
            for q in questions:
                atomic_json(run / 'completed' / (q['question_id'] + '.json'),
                            dict(input=q, execution_status='completed', annotation=dict(findings=findings)))
            summarize(run, questions, load_json(run / 'snapshot/gold.json'))
            review = load_json(run / 'gold_review.json')
            self.assertEqual([(r['question_id'], r['ref']) for r in review], [('2', 'table#row=1')])
            self.assertEqual(load_json(run / 'flagged_sources.json'), [])
            summarize(run, questions)
            flags = load_json(run / 'flagged_sources.json')
            self.assertEqual(len(flags), 1)
            self.assertEqual(flags[0]['source_record_id'], 'table')
            self.assertEqual(len(flags[0]['findings']), 4)

    def test_prompt(self):
        row = dict(question_id='987654', question='Who?', answers=[dict(label='Alice')],
                   evidence_refs=['PRIVATE'], domain='PRIVATE')
        prompt = render(project(row))
        self.assertNotIn('PRIVATE', prompt)
        self.assertNotIn('987654', prompt)
        self.assertIn('Alice', prompt)

    def test_repeated_corpus_rejected(self):
        from unittest.mock import patch
        with patch('sys.argv', ['screen', '--corpus', 'A', '--corpus', 'B',
                                '--questions', 'qa', '--out', 'runs/mock']), patch('sys.stderr'):
            with self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)
