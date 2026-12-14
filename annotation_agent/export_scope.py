"""Extract one scope from the release before screening."""
import argparse
from collections import Counter
import json
from pathlib import Path
from run_screening import ROOT, FILES, atomic_json, lines, segment_key, SingleValue

LABELS = {f'D{i}': f'distractor_{i}' for i in (1, 2, 3)}
LABELS['DE'] = 'golden_evidence'
DATA_ROOT = ROOT.parent / 'Data'


def prepare_corpus(data, folder, label):
    """Keep only eligible records. The MCP server has no annotation file."""
    ids = {}
    refs = {}
    for row in lines(data / 'evidence_annotations.jsonl'):
        if row['collection'] != label:
            continue
        rid = row['source_record_id']
        if rid in ids or bool(row['gold_units']) != (row['collection'] == 'golden_evidence'):
            raise ValueError(f'Invalid source membership: {rid}')
        for unit in row['gold_units']:
            if unit['ref'] in refs:
                raise ValueError('Duplicate evidence reference')
            refs[unit['ref']] = segment_key(rid, unit['selector'])
        ids[rid] = (row['source_type'], row['collection'])
    if not ids:
        raise ValueError('Missing requested collection')
    gold = {}
    for q in lines(data / 'qa_pairs.jsonl'):
        gold[q['question_id']] = [refs[ref] for ref in q['evidence_refs']] if refs else []
    atomic_json(folder / 'gold.json', gold)
    counts = Counter()
    with (folder / 'membership.jsonl').open('w') as mapping:
        for kind, name in FILES.items():
            filename = name + '.jsonl'
            with (folder / filename).open('w') as stream:
                for record in lines(data / 'data_repository' / filename):
                    rid = record['record_uid' if kind == 'kb' else 'evidence_id']
                    if rid not in ids:
                        continue
                    source, _ = ids.pop(rid)
                    if source != kind:
                        raise ValueError(f'Source mismatch: {rid}')
                    counts[label] += 1
                    print(json.dumps([rid, label]), file=mapping)
                    print(json.dumps(record, ensure_ascii=False), file=stream)
    if ids:
        raise ValueError(f'Missing records: {len(ids)}')
    return counts



def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--scope', choices=LABELS, required=True, action=SingleValue)
    parser.add_argument('--data', type=Path, default=DATA_ROOT)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    print(prepare_corpus(args.data, args.out, LABELS[args.scope]))


if __name__ == '__main__':
    main()
