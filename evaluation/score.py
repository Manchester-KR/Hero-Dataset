"""Score data segment retrieval and Answer Set EM for submitted HERO-QA questions."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from answer_matcher import answer_text, normalize_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'baseline/naive_rag/src'))
from naive_rag.serialization.identity import validate_atomic_record
from segments import gold_segment_ids, segment_eligibility

DEFAULT_DATA = ROOT / 'Data'
DATASET_VERSION = '1.1.1'
REVIEWED_FINGERPRINT = '796b254d55bf4e9a756f269213ad9c18cf52f3928707cc3ee29df47c91a536d8'
DATA_FORMAT_VERSION = '1.1.0'
LEGACY_VERSION = '1.0.0'
GOLD_VERSION = 'human-curated-final500-2026-11-25-atomic-kg-v1.0.0'
VERSION = 'hero-quality-scorer-v16'
DEFAULT_K = 50


def metric_names(k):
    if type(k) is not int or k < 1:
        raise ValueError('rank cutoff K must be a positive integer')
    return (f'MRR@{k}', f'Hit@{k}', 'Precision', 'Recall', 'Answer Set EM', 'Answer LLM')


def add_rank_argument(parser):
    parser.add_argument('--k', '--rank-k', type=int, default=DEFAULT_K,
                        help='Positive rank cutoff for Hit and MRR only (default: 50)')


METRICS = metric_names(DEFAULT_K)
UNAVAILABLE_METRICS = dict.fromkeys(
    ('Sufficiency@5', 'Sufficiency@10', 'Grounded EM'),
    'Not reported: the public gold references do not specify sufficient AND/OR proof combinations.')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def nonnegative_index(value):
    return type(value) is int and value >= 0


def resolve_citation(citation, records):
    """Validate citation structure using only the Data Corpus."""
    if not isinstance(citation, dict) or set(citation) != {'source_record_id', 'selector'}:
        raise ValueError('citation requires exactly source_record_id and selector')
    rid = citation['source_record_id']
    if not isinstance(rid, str) or rid not in records:
        raise ValueError('unknown citation source_record_id')
    selector = citation['selector']
    if not isinstance(selector, dict):
        raise ValueError('selector must be an object')
    source, parent = records[rid]
    unit = selector.get('unit')
    if source == 'kb' and unit == 'statement':
        if set(selector) != {'unit'} or 'targets' in parent or 'multi_target' in parent:
            raise ValueError('atomic KG citation requires only unit=statement')
        return rid
    if source == 'table' and unit == 'table_row':
        if set(selector) - {'unit', 'row_index', 'whole_table'}:
            raise ValueError('unknown table-row selector field')
        index = selector.get('row_index')
        if not nonnegative_index(index) or index >= len(parent['rows']):
            raise ValueError('row_index outside table')
        if 'whole_table' in selector and selector['whole_table'] is not False:
            raise ValueError('table_row cannot select whole_table')
        return rid + '#row=' + str(index)
    if source == 'table' and unit == 'whole_table':
        if set(selector) - {'unit', 'whole_table'} or selector.get('whole_table', True) is not True:
            raise ValueError('invalid whole-table selector')
        return rid + '#table=all'
    if source == 'info' and unit == 'infobox_field':
        if set(selector) - {'unit', 'field', 'field_occurrence', 'row_index'}:
            raise ValueError('unknown InfoBox selector field')
        field, occurrence = selector.get('field'), selector.get('field_occurrence')
        if not isinstance(field, str) or not nonnegative_index(occurrence):
            raise ValueError('InfoBox requires field and field_occurrence')
        rows = [row for row in parent['rows'] if row.get('field') == field]
        if occurrence >= len(rows):
            raise ValueError('InfoBox field occurrence does not exist')
        if 'row_index' in selector and (not nonnegative_index(selector['row_index']) or
                                      selector['row_index'] != rows[occurrence]['row_idx']):
            raise ValueError('row_index conflicts with InfoBox field occurrence')
        # A JSON key avoids ambiguity from punctuation in field names.
        return canonical([rid, field, occurrence])
    if source == 'info' and unit == 'infobox_row':
        if set(selector) != {'unit', 'row_index'}:
            raise ValueError('InfoBox row requires only unit and row_index')
        index = selector['row_index']
        if not nonnegative_index(index) or index >= len(parent['rows']):
            raise ValueError('row_index outside InfoBox')
        row = parent['rows'][index]
        if row.get('row_type') != 'image_caption' or row.get('field'):
            raise ValueError('infobox_row must select an image caption without a field')
        return rid + '#row=' + str(index)
    raise ValueError('selector unit does not match the source type')


def load_assets(data_dir=DEFAULT_DATA):
    """Load QA Pairs, the Data Corpus and Evidence Annotations."""
    data_dir = Path(data_dir).resolve()
    annotations_path = data_dir / 'evidence_annotations.jsonl'
    qa_path = data_dir / 'qa_pairs.jsonl'
    qa_rows = read_jsonl(qa_path)
    if any(not isinstance(sample, dict) or not isinstance(sample.get('question_id'), str)
           or not sample['question_id'] for sample in qa_rows):
        raise ValueError('QA requires nonempty string question IDs')
    samples = {sample['question_id']: sample for sample in qa_rows}
    if not samples or len(samples) != len(qa_rows):
        raise ValueError('expected a nonempty QA file with unique question IDs')
    has_split = any('source_split' in sample for sample in qa_rows)
    if has_split:
        for qid, sample in samples.items():
            if sample.get('source_split') not in ('train', 'dev', 'test'):
                raise ValueError('missing or invalid source_split: ' + qid)
    records = {}
    corpus_files = {'kb': ('data_repository/kg.jsonl', 'record_uid'),
                    'table': ('data_repository/tables.jsonl', 'evidence_id'),
                    'info': ('data_repository/infoboxes.jsonl', 'evidence_id')}
    for source, (relative, id_key) in corpus_files.items():
        path = data_dir / relative
        parents = read_jsonl(path)
        if not parents:
            raise ValueError('empty complete corpus file: ' + relative)
        for parent in parents:
            rid = parent.get(id_key) if isinstance(parent, dict) else None
            if not isinstance(rid, str) or not rid or rid in records or parent.get('source') != source:
                raise ValueError('invalid, duplicate or mismatched source record ID')
            if source == 'kb':
                validate_atomic_record(parent)
            records[rid] = (source, parent)
    units, annotated = {}, set()
    with annotations_path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            annotation = json.loads(line)
            if (not isinstance(annotation, dict) or set(annotation) != {
                    'source_record_id', 'source_type', 'repository_file', 'upstream', 'collection', 'gold_units'}):
                raise ValueError('invalid evidence annotation fields')
            rid = annotation['source_record_id']
            if not isinstance(rid, str) or rid not in records or rid in annotated:
                raise ValueError('unknown or duplicate annotated source_record_id')
            source = records[rid][0]
            if (annotation['source_type'] != source or annotation['repository_file'] != corpus_files[source][0]
                    or not isinstance(annotation['upstream'], dict)):
                raise ValueError('annotation source or provenance mismatch: ' + rid)
            collection, gold_units = annotation['collection'], annotation['gold_units']
            if (collection not in ('golden_evidence', 'distractor_1', 'distractor_2', 'distractor_3')
                    or not isinstance(gold_units, list) or bool(gold_units) != (collection == 'golden_evidence')):
                raise ValueError('annotation collection conflicts with gold_units: ' + rid)
            for unit in gold_units:
                if (not isinstance(unit, dict) or set(unit) != {'ref', 'selector'}
                        or not isinstance(unit['ref'], str) or not unit['ref'] or unit['ref'] in units):
                    raise ValueError('invalid or duplicate annotated evidence ref')
                if source == 'kb' and (unit['ref'] != rid or unit['selector'] != {'unit': 'statement'}):
                    raise ValueError('KG gold ref must be the atomic record ID with unit=statement')
                units[unit['ref']] = {**unit, 'source_record_id': rid}
            annotated.add(rid)
    if annotated != records.keys():
        raise ValueError('evidence annotations must cover every complete corpus record')
    gold, used_refs = {}, set()
    for qid, sample in samples.items():
        refs = sample.get('evidence_refs')
        if (not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in units for ref in refs)
                or len(refs) != len(set(refs))):
            raise ValueError('QA requires unique, known evidence_refs: ' + qid)
        gold[qid] = {'question_id': qid, 'evidence': [units[ref] for ref in refs]}
        used_refs.update(refs)
    if used_refs != units.keys():
        raise ValueError('annotated gold units must be referenced by QA')
    eligible = segment_eligibility(records)
    citation_maps = {}
    for qid, row in gold.items():
        sample = samples[qid]
        if not isinstance(sample.get('question'), str) or not sample['question'].strip() or not sample.get('answers'):
            raise ValueError('QA requires a question and nonempty answers: ' + qid)
        if not isinstance(sample['answers'], list):
            raise ValueError('QA answers must be a nonempty array: ' + qid)
        items = []
        for index, answer in enumerate(sample['answers']):
            if (not isinstance(answer, dict) or set(answer) != {'id', 'label'} or
                    not all(isinstance(value, str) for value in answer.values()) or not answer['label'].strip()):
                raise ValueError('QA answers require string id and nonempty label: ' + qid)
            items.append({'gold_item_id': qid + '::answer::' + str(index),
                          'canonical_id': answer['id'] if re.fullmatch(r'Q[1-9]\d*', answer['id']) else None,
                          'label': answer['label']})
        mapping = {}
        for evidence in row['evidence']:
            key = resolve_citation({k: evidence[k] for k in ('source_record_id', 'selector')}, records)
            mapping.setdefault(key, set()).add(evidence['ref'])
        citation_maps[qid] = mapping
        row['answer_items'] = items
        row['relevant_segment_ids'] = gold_segment_ids(row['evidence'], records, eligible)
    fingerprints = {}
    for relative in ('qa_pairs.jsonl', 'evidence_annotations.jsonl',
                     *(relative for relative, _ in corpus_files.values())):
        with (data_dir / relative).open('rb') as stream:
            fingerprints[relative] = hashlib.file_digest(stream, 'sha256').hexdigest()
    fingerprint = hashlib.sha256(canonical(fingerprints).encode('utf-8')).hexdigest()
    reviewed = fingerprint == REVIEWED_FINGERPRINT
    context = {
        'evaluator_version': VERSION, 'gold_version': 'human-curated-final500-2026-12-15-atomic-kg-v1.1.1' if reviewed else GOLD_VERSION,
        'dataset_version': DATASET_VERSION if reviewed else (DATA_FORMAT_VERSION if has_split else LEGACY_VERSION),
        'data_format_version': DATA_FORMAT_VERSION if has_split else LEGACY_VERSION,
        'retrieval_granularity': 'data_segment',
        'retrieval_units': {'kb': 'statement', 'table': 'table_row', 'info': 'infobox_field'},
        'answer_matching_version': 'normalized_text_v2',
        'answer_normalization': 'NFC, casefold, collapse whitespace, trim; preserve all punctuation and symbols',
        'data_fingerprint': fingerprint,
    }
    return {'gold': gold, 'samples': samples, 'records': records,
            'citation_maps': citation_maps, 'context': context, 'segment_eligibility': eligible}


def validate_submissions(rows, assets):
    submissions, errors = {}, []
    for line, row in enumerate(rows, start=1):
        try:
            if not isinstance(row, dict) or set(row) - {
                    'question_id', 'status', 'retrieved_segment_ids',
                    'answers', 'answer_text', 'citations'}:
                raise ValueError('expected a prediction object with supported fields only, using retrieved_segment_ids for retrieval')
            qid = row.get('question_id')
            if not isinstance(qid, str) or qid not in assets['gold']:
                raise ValueError('unknown question_id; use a string ID')
            if qid in submissions:
                raise ValueError('duplicate question_id')
            submissions[qid] = row
            if row.get('status', 'completed') not in {'completed', 'failed', 'timeout', 'refused'}:
                raise ValueError('unknown status')
            if 'answer_text' in row and not isinstance(row['answer_text'], str):
                raise ValueError('answer_text must be a string')
            segments = row.get('retrieved_segment_ids', [])
            if not isinstance(segments, list):
                raise ValueError('retrieved_segment_ids must be a list of IDs')
            if any(not isinstance(uid, str) or uid not in assets['segment_eligibility'] for uid in segments):
                raise ValueError('ranking contains an unknown segment ID')
            answers = row.get('answers', [])
            if not isinstance(answers, list):
                raise ValueError('answers must be an array of independent answer items')
            for answer in answers:
                if not isinstance(answer, (str, dict)):
                    raise ValueError('answer must be text or an object with a label/canonical ID')
                if isinstance(answer, dict) and (set(answer) - {'label', 'text', 'id', 'canonical_id'} or
                        any(not isinstance(v, str) for v in answer.values())):
                    raise ValueError('answer object has unknown fields or non-string values')
                if isinstance(answer, dict):
                    cid = answer.get('canonical_id')
                    if cid and not re.fullmatch(r'Q[1-9]\d*', cid):
                        raise ValueError('canonical_id must be a Wikidata QID')
                    if cid and re.fullmatch(r'Q[1-9]\d*', answer.get('id', '')) and answer['id'] != cid:
                        raise ValueError('answer has conflicting entity IDs')
                    if 'text' in answer and 'label' in answer and answer['text'] != answer['label']:
                        raise ValueError('answer has conflicting text and label fields')
            citations = row.get('citations', [])
            if not isinstance(citations, list):
                raise ValueError('citations must be an array')
            for citation in citations:
                resolve_citation(citation, assets['records'])
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({'line': line, 'question_id': row.get('question_id') if isinstance(row, dict) else None,
                           'error': str(exc)})
    if not submissions and not errors:
        errors.append({'error': 'prediction file must contain at least one question'})
    return submissions, errors


def answer_scores(qid, answers, assets):
    predicted = {normalize_text(answer_text(answer)) for answer in answers} - {''}
    gold = {normalize_text(item['label']) for item in assets['gold'][qid]['answer_items']} - {''}
    matches = predicted & gold
    return {'Answer Set EM': int(predicted == gold), 'matches': sorted(matches),
            'prediction_count': len(predicted), 'gold_count': len(gold)}


def evaluate(submissions, assets, k=DEFAULT_K):
    names = metric_names(k)
    if not submissions:
        raise ValueError('prediction file must contain at least one question')
    results = []
    for qid, row in submissions.items():
        gold = assets['gold'][qid]
        status = row.get('status', 'completed')
        result = {'question_id': qid, 'status': status, **{metric: 0 for metric in names}}
        eligible = assets['segment_eligibility']
        ranking = list(dict.fromkeys(uid for uid in row.get('retrieved_segment_ids', []) if eligible[uid]))
        positives = set(gold['relevant_segment_ids'])
        result.update(retrieved_segments=len(ranking), gold_segments=len(positives))
        hits = sum(uid in positives for uid in ranking)
        result['Precision'] = hits / len(ranking) if ranking else 0
        result['Recall'] = hits / len(positives) if positives else 0
        first = next((i for i, uid in enumerate(ranking[:k], 1) if uid in positives), None)
        result[f'Hit@{k}'] = int(first is not None)
        result[f'MRR@{k}'] = 1 / first if first else 0
        if status == 'completed':
            result['Answer LLM'] = None
            result.update(answer_scores(qid, row.get('answers', []), assets))
            selected_keys = {resolve_citation(c, assets['records'])
                             for c in row.get('citations', [])}
            result['unconfirmed_citation_keys'] = sorted(selected_keys - set(assets['citation_maps'][qid]))
        results.append(result)
    metrics = {}
    for name in names:
        values = [row[name] for row in results]
        metrics[name] = None if any(value is None for value in values) else 100 * sum(values) / len(results)
    summary = {'retrieval_granularity': 'data_segment', 'status': 'scored', 'questions': len(results),
               'answer_llm_status': 'not_evaluated' if any(row['Answer LLM'] is None for row in results) else 'scored',
               'received_questions': len(submissions),
               'reference_questions': len(assets['gold']),
               'unsuccessful_questions': sum(row['status'] in {'failed', 'timeout', 'refused'} for row in results),
               'unit': 'percent', 'metrics': metrics,
               'rank_cutoff': k, 'supported_metrics': list(names), 'unavailable_metrics': UNAVAILABLE_METRICS,
               'dataset_version': assets['context'].get('dataset_version', LEGACY_VERSION),
               'gold_version': assets['context']['gold_version'], 'evaluator_version': VERSION,
               'scope': 'submitted_question_ids',
               'efficiency': 'Not computed here; use summarize.py with baseline generation traces.'}
    return summary, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    add_rank_argument(parser)
    args = parser.parse_args()
    if args.k < 1:
        parser.error('rank cutoff K must be a positive integer')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('output directory is nonempty; use a new directory to preserve previous runs')
    try:
        assets = load_assets(args.data_dir)
        rows = read_jsonl(args.predictions)
        submissions, errors = validate_submissions(rows, assets)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if errors:
            write_json(args.output_dir / 'validation_errors.json', errors)
            print('Submission rejected; see validation_errors.json. No scores were produced.', file=sys.stderr)
            return 2
        summary, results = evaluate(submissions, assets, args.k)
        write_json(args.output_dir / 'run_manifest.json', {**assets['context'],
                   'rank_cutoff': args.k, 'predictions': str(args.predictions.resolve())})
        write_json(args.output_dir / 'summary.json', summary)
        write_jsonl(args.output_dir / 'per_question.jsonl', results)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print('Cannot score: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
