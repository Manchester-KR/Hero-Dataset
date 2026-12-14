"""Local corpus search and exact evidence readback; no QA or human labels loaded."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import parse_qs, quote

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('ANNOTATION_CORPUS', ROOT / 'examples' / 'corpus')).resolve()
INDEX = ROOT / '.cache' / (hashlib.sha256(str(DATA).encode()).hexdigest()[:16] + '.sqlite')
FILES = {'kb': 'kg', 'table': 'tables', 'info': 'infoboxes'}
FACT_KEYS = ('evidence_id', 'statement_guid', 'subject_qid', 'subject_label', 'pid',
             'property_label', 'value', 'rank', 'qualifiers', 'wikidata_statement',
             'rev_id', 'rev_timestamp', 'kb_snapshot', 'resolution_status', 't0_status')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def facts(record):
    return record.get('targets') or [record]


def current_fact(fact):
    if not fact.get('wikidata_statement'):
        raise ValueError('This KG target is unrecovered; it cannot support an answer')
    return {key: fact[key] for key in FACT_KEYS if key in fact}


def searchable(record, kind):
    if kind == 'kb':
        return [current_fact(f) for f in facts(record) if f.get('wikidata_statement')]
    return {key: record[key] for key in ('page_title', 'anchor_id', 'anchor_ids',
            'section_path', 'header', 'rows', 'template') if key in record}


def fingerprint(data):
    """Bind the index to local file identities, sizes and modification times."""
    files = [Path(data) / (name + '.jsonl') for name in FILES.values()]
    stats = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    return hashlib.sha256(json.dumps(stats).encode()).hexdigest()


def locations(body):
    for number, line in enumerate(body, 1):
        if line.strip():
            yield number, body.tell() - len(line), line


def build_index(data=DATA, index=INDEX):
    index.parent.mkdir(parents=True, exist_ok=True)
    snapshot = fingerprint(data)
    if index.exists():
        with sqlite3.connect(f'file:{index}?mode=ro', uri=True) as con:
            stored = dict(con.execute('select key,value from metadata'))
        if stored.get('corpus_snapshot') != snapshot:
            raise ValueError('Existing search index belongs to another corpus snapshot')
        return stored
    pending = index.with_suffix('.building.sqlite')
    if pending.exists():
        pending.unlink()
    con = sqlite3.connect(pending)
    try:
        con.executescript('''
        create table records(uid text primary key, kind text not null, line_no integer,
          byte_offset integer, byte_len integer, title text);
        create table entities(uid text, entity_id text, primary key(uid,entity_id));
        create index entity_lookup on entities(entity_id);
        create virtual table search using fts5(uid unindexed, text, tokenize='unicode61');
        create table metadata(key text primary key,value text);
        ''')
        counts = {}
        for kind, filename in FILES.items():
            count = 0
            with (data / f'{filename}.jsonl').open('rb') as body:
                for number, offset, line in locations(body):
                    record = json.loads(line)
                    uid = record['record_uid'] if kind == 'kb' else record['evidence_id']
                    title = record.get('subject_label', '') if kind == 'kb' else record.get('page_title', '')
                    con.execute('insert into records values(?,?,?,?,?,?)',
                                (uid, kind, number, offset, len(line), title))
                    content = json.dumps(searchable(record, kind), ensure_ascii=False)
                    con.execute('insert into search(uid,text) values(?,?)', (uid, content))
                    qids = set(re.findall(r'\bQ\d+\b', content))
                    con.executemany('insert or ignore into entities values(?,?)', ((uid, q) for q in qids))
                    count += 1
            counts[kind] = count
            print(json.dumps({'indexed': kind, 'count': count}), flush=True)
        metadata = {'corpus_snapshot': snapshot, 'index_format': 'v1',
                    'counts': json.dumps(counts), 'data_root': str(data.resolve())}
        con.executemany('insert into metadata values(?,?)', metadata.items())
        con.commit()
        if con.execute('pragma integrity_check').fetchone()[0] != 'ok':
            raise ValueError('Search index failed the SQLite integrity check')
        con.close()
        os.replace(pending, index)
        return metadata
    except BaseException:
        con.close()
        pending.unlink(missing_ok=True)
        raise


class Corpus:
    def __init__(self, data=DATA, index=INDEX):
        self.data, self.index = Path(data), Path(index)
        self.con = sqlite3.connect(f'file:{self.index}?mode=ro', uri=True)
        self.con.row_factory = sqlite3.Row
        metadata = dict(self.con.execute('select key,value from metadata'))
        if metadata.get('corpus_snapshot') != fingerprint(self.data):
            raise ValueError('Corpus and index versions differ; rebuild the index')

    def close(self):
        self.con.close()

    def search(self, query='', entity_id='', source='all', offset=0, limit=10):
        if source not in ['all', *FILES] or type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError('Invalid source or pagination; limit must be 1..20')
        if entity_id and not re.fullmatch(r'Q\d+', entity_id):
            raise ValueError('entity_id must be a Q identifier')
        tokens = re.findall(r'[^\W_]+', query, flags=re.UNICODE)
        if not tokens and not entity_id:
            raise ValueError('Provide a text query or entity_id')
        joins, where, args = [], [], []
        if tokens:
            joins.append('join search on search.uid=r.uid')
            where.append('search match ?')
            args.append(' AND '.join('"' + token + '"' for token in tokens))
        if entity_id:
            where.append('exists(select 1 from entities e where e.uid=r.uid and e.entity_id=?)')
            args.append(entity_id)
        if source != 'all':
            where.append('r.kind=?'); args.append(source)
        sql = ' from records r ' + ' '.join(joins) + ' where ' + ' and '.join(where)
        total = self.con.execute('select count(*)' + sql, args).fetchone()[0]
        order = 'bm25(search),r.uid' if tokens else 'r.uid'
        rows = self.con.execute('select r.*' + sql + ' order by ' + order + ' limit ? offset ?', [*args, limit, offset]).fetchall()
        return {'total': total, 'offset': offset, 'has_more': offset + len(rows) < total,
                'results': [{'record_uid': row['uid'], 'source': row['kind'], 'title': row['title']} for row in rows]}

    def _record(self, uid):
        pos = self.con.execute('select * from records where uid=?', (uid,)).fetchone()
        if not pos:
            raise ValueError('Unknown record_uid')
        filename = self.data / (FILES[pos['kind']] + '.jsonl')
        with filename.open('rb') as body:
            body.seek(pos['byte_offset']); raw = body.read(pos['byte_len'])
        record = json.loads(raw)
        actual = record.get('record_uid') if pos['kind'] == 'kb' else record['evidence_id']
        if actual != uid:
            raise ValueError('Index readback identity mismatch')
        locator = {'file': str(filename.relative_to(self.data)), 'record_uid': uid,
                   'line_no': pos['line_no'], 'byte_offset': pos['byte_offset'], 'byte_len': pos['byte_len']}
        return record, pos['kind'], locator

    def get_record(self, record_uid):
        record, kind, locator = self._record(record_uid)
        context = {key: record[key] for key in ('page_title', 'anchor_id', 'anchor_ids',
                   'section_path', 'rev_id', 'page_id', 'subject_qid', 'subject_label') if key in record}
        if kind == 'kb':
            units = []
            for i, fact in enumerate(facts(record)):
                if fact.get('wikidata_statement'):
                    units.append({'ref': f'{record_uid}#target={i}', 'fact': current_fact(fact)})
            content = units
        elif kind == 'table':
            content = {**self._header(record), 'rows': record['rows'],
                       'row_refs': [f'{record_uid}#row={i}' for i in range(len(record['rows']))],
                       'whole_table_ref': record_uid + '#table=all'}
        else:
            occurrences, content = {}, []
            for row in record['rows']:
                key = row.get('field')
                if not key:
                    continue
                occurrence = occurrences.get(key, 0); occurrences[key] = occurrence + 1
                content.append({'ref': f'{record_uid}#field={quote(key, safe="")}&occurrence={occurrence}', 'field': row})
        return {'record_uid': record_uid, 'source': kind, 'navigation_only': True,
                'context': context, 'content': content, 'locator': locator}

    @staticmethod
    def _header(record):
        return {key: record[key] for key in ('header', 'header_text_items', 'header_item_boundaries') if key in record}

    def read_evidence(self, ref):
        uid, sep, fragment = ref.partition('#')
        if not sep:
            raise ValueError('Evidence ref requires a target, row, field, or whole-table selector')
        selector = parse_qs(fragment, keep_blank_values=True, strict_parsing=True)
        if any(len(v) != 1 for v in selector.values()):
            raise ValueError('Duplicate selector values')
        record, kind, locator = self._record(uid)
        context = {key: record[key] for key in ('page_title', 'anchor_id', 'anchor_ids',
            'section_path', 'rev_id', 'page_id', 'subject_qid', 'subject_label') if key in record}
        if kind == 'kb' and set(selector) == {'target'}:
            i = int(selector['target'][0])
            if not 0 <= i < len(facts(record)):
                raise ValueError('KG target index outside record')
            raw = current_fact(facts(record)[i]); locator['target_index'] = i
        elif kind == 'table' and set(selector) == {'row'}:
            i = int(selector['row'][0])
            if not 0 <= i < len(record['rows']):
                raise ValueError('Table row index outside table')
            raw = {**self._header(record), 'row': record['rows'][i]}; locator['row_index'] = i
        elif kind == 'table' and selector == {'table': ['all']}:
            raw = {**self._header(record), 'rows': record['rows']}; locator['whole_table'] = True
        elif kind == 'info' and set(selector) == {'field', 'occurrence'}:
            key, i = selector['field'][0], int(selector['occurrence'][0])
            matches = [row for row in record['rows'] if row.get('field') == key]
            if not 0 <= i < len(matches):
                raise ValueError('InfoBox field occurrence outside box')
            raw = matches[i]; locator.update(field=key, occurrence=i, row_index=raw['row_idx'])
            context['infobox_headers'] = [row for row in record['rows'] if row.get('row_type') == 'header']
        else:
            raise ValueError('Selector does not match the permitted evidence unit')
        return {'ref': ref, 'source': kind, 'raw': raw, 'context': context, 'locator': locator}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('build')
    search = sub.add_parser('search')
    search.add_argument('--query', default=''); search.add_argument('--entity', default='')
    search.add_argument('--source', default='all'); search.add_argument('--offset', type=int, default=0)
    read = sub.add_parser('read'); read.add_argument('ref')
    args = parser.parse_args()
    if args.command == 'build':
        result = build_index()
    else:
        corpus = Corpus()
        try:
            result = corpus.search(args.query, args.entity, args.source, args.offset) if args.command == 'search' else corpus.read_evidence(args.ref)
        finally:
            corpus.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
