"""Search a single corpus for potential answer evidence."""
import argparse
from collections import Counter, defaultdict
import fcntl
import shutil
from functools import partial
import json
from pathlib import Path

from corpus import Corpus, FILES, build_index, fingerprint, sha
from run_annotation import ROOT, atomic_json, check_shape, MODEL, EFFORT, load_json, invoke, run_one

PROMPT = ROOT / 'screening_prompt_en.txt'
SCHEMA = ROOT / 'screening_output.schema.json'


def lines(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def project(row):
    qid = row['question_id']
    if not isinstance(qid, str) or not qid.isascii() or not qid.isdigit():
        raise ValueError('Invalid question ID')
    if not isinstance(row['question'], str) or not row['question'].strip():
        raise ValueError('Missing question')
    labels = [answer['label'] for answer in row['answers']]
    if not labels or any(not isinstance(s, str) or not s.strip() for s in labels):
        raise ValueError('Missing confirmed answers')
    return dict(question_id=qid, question=row['question'], gold_answers=labels)


def validate(output, question, corpus, trace):
    check_shape(output, load_json(SCHEMA))

    searched = set()
    opened = set()
    reads = {}
    for event in trace:
        if event['is_error']:
            continue
        args = event['arguments']
        if event['tool'] == 'search_corpus':
            searched.add(args.get('source', 'all'))
        elif event['tool'] == 'get_record':
            opened.add(args['record_uid'])
        elif event['tool'] == 'read_evidence':
            reads[args['ref']] = event['result']
    if not set(FILES) <= searched or not all(s.strip() for s in output['search_review'].values()):
        raise ValueError('Search and summarize kb, table and info separately')
    findings = []
    seen = set()
    for item in output['findings']:
        ref = item['ref']
        if ref in seen or ref not in reads or not item['fact'].strip() or not item['support'].strip():
            raise ValueError('Each finding needs a unique verified reference, fact and explanation')
        seen.add(ref)
        actual = corpus.read_evidence(ref)
        locator = actual['locator']
        rid = locator['record_uid']
        if rid not in opened or actual != reads[ref]:
            raise ValueError('Unverified source or mismatched readback')
        if locator.get('whole_table') or locator.get('target_index', 0) != 0:
            raise ValueError('Select a row or atomic statement')
        if actual['source'] == 'info':
            raw = actual['raw']
            if raw.get('row_type') in ('header', 'image_caption') or not raw.get('field', '').strip():
                raise ValueError('Select an infobox key-value occurrence')
            if not (raw.get('value') or raw.get('value_items') or raw.get('cells')):
                raise ValueError('Empty infobox value')
        findings.append(dict(**item, source_record_id=rid, evidence=actual))
    return dict(output, question_id=question['question_id'], findings=findings)


def segment_key(rid, selector):
    unit = selector['unit']
    if unit == 'infobox_field':
        return rid, unit, selector['field'], selector['field_occurrence']
    if unit in ('table_row', 'infobox_row'):
        return rid, unit, selector['row_index']
    if unit in ('statement', 'whole_table'):
        return rid, unit
    raise ValueError(f'Unsupported selector {unit}')


def covered_by_gold(existing, rid, selector):
    if selector['unit'] == 'table_row' and (rid, 'whole_table') in existing:
        return True
    return segment_key(rid, selector) in existing


def selector_for(evidence):
    loc = evidence['locator']
    if evidence['source'] == 'kb':
        return {'unit': 'statement'}
    if evidence['source'] == 'table':
        return dict(unit='table_row', row_index=loc['row_index'], whole_table=False)
    return dict(unit='infobox_field', field=loc['field'], field_occurrence=loc['occurrence'],
                row_index=loc['row_index'])


def summarize(directory, questions, gold=None):
    known = gold or {}
    existing = {qid: {tuple(key) for key in keys} for qid, keys in known.items()}
    hits = defaultdict(list)
    additions = []
    failed = []
    matched = 0
    for q in questions:
        qid = q['question_id']
        path = directory / 'completed' / (qid + '.json')
        if not path.exists():
            failed.append(qid)
            continue
        record = load_json(path)
        if record['input'] != q or record['execution_status'] != 'completed':
            raise ValueError('Saved question mismatch')
        for item in record['annotation']['findings']:
            rid = item['source_record_id']
            selector = selector_for(item['evidence'])
            finding = dict(question_id=qid, selector=selector,
                           **{k: item[k] for k in ('ref', 'kind', 'fact', 'support')})
            if gold is None:
                hits[rid].append(finding)
                continue
            if covered_by_gold(existing[qid], rid, selector):
                matched += 1
                continue
            additions.append(dict(**finding, source_record_id=rid, question=q['question'],
                                  gold_answers=q['gold_answers'], evidence=item['evidence'],
                                  human_decision='pending'))
    flags = []
    for rid, findings in hits.items():
        status = 'exclude_candidate' if any(f['kind'] != 'uncertain' for f in findings) else 'review'
        flags.append(dict(source_record_id=rid, status=status, findings=findings))
    atomic_json(directory / 'flagged_sources.json', flags)
    atomic_json(directory / 'gold_review.json', additions)
    atomic_json(directory / 'summary.json', dict(questions=len(questions), incomplete=failed,
                existing_gold_hits=matched, pending_gold_links=len(additions),
                flagged_by_status=Counter(f['status'] for f in flags),
                coverage='agent_search', human_review='pending'))
    if failed:
        raise RuntimeError('Incomplete screening. Inspect execution_failed and attempts.')


class SingleValue(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f'{option_string} accepts exactly one value per run')
        setattr(namespace, self.dest, values)


def render(question):
    payload = {key: question[key] for key in ('question', 'gold_answers')}
    return PROMPT.read_text(encoding='utf-8').replace(
        '{{INPUT_JSON}}', json.dumps(payload, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--corpus', type=Path, required=True, action=SingleValue)
    parser.add_argument('--questions', type=Path, required=True, action=SingleValue)
    parser.add_argument('--gold', type=Path, action=SingleValue)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    directory = args.out.resolve()
    data = args.corpus.resolve()
    if ROOT / 'runs' not in directory.parents or directory == data:
        parser.error('Use a separate output directory under annotation_agent/runs')
    questions = [project(row) for row in lines(args.questions)]
    ids = {q['question_id'] for q in questions}
    if not questions or len(ids) != len(questions):
        parser.error('Provide unique QA pairs')
    gold = load_json(args.gold) if args.gold else None
    if args.gold and (not isinstance(gold, dict) or not ids <= gold.keys()):
        parser.error('Missing gold mapping for one or more questions')
    code = [Path(__file__), PROMPT, SCHEMA, ROOT / 'run_annotation.py',
            ROOT / 'corpus.py', ROOT / 'corpus_mcp.py']
    config = dict(backend='codex', model=MODEL, effort=EFFORT, corpus=str(data),
                  fingerprint=fingerprint(data), questions=sha(args.questions),
                  gold=sha(args.gold) if args.gold else None,
                  code={p.name: sha(p) for p in code})
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = directory / 'run.json'
        if manifest.exists():
            if load_json(manifest) != config:
                raise ValueError('Inputs changed. Use a new run directory.')
        elif any(p.name != '.lock' for p in directory.iterdir()):
            raise ValueError('Use an empty run directory')
        else:
            atomic_json(manifest, config)
        index = directory / 'search.sqlite'
        print(json.dumps(dict(questions=len(questions), index=build_index(data, index))), flush=True)
        if args.prepare_only:
            return
        codex = shutil.which('codex')
        if not codex:
            raise RuntimeError('Codex CLI unavailable')
        call = partial(invoke, data=data, index=index, schema=SCHEMA)
        corpus = Corpus(data, index)
        try:
            for number, question in enumerate(questions, 1):
                if fingerprint(data) != config['fingerprint']:
                    raise ValueError('Corpus changed during screening')
                record = run_one(question, directory, corpus, timeout=1800, codex=codex,
                                 model=MODEL, invoke=call, project=dict, render=render,
                                 validate=validate)
                print(number, question['question_id'], record['execution_status'], flush=True)
                if number == 1 and record['execution_status'] != 'completed':
                    raise RuntimeError('First question failed. Inspect attempts before continuing.')
        finally:
            corpus.close()
        summarize(directory, questions, gold)


if __name__ == '__main__':
    main()
