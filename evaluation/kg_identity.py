"""canonical-v1: exact subject/raw mainsnak/qualifier-set JSON, SHA-256 UTF-8.

Only snak hashes, qualifier ordering and identical repeated qualifier snaks are
excluded. All raw datavalue fields remain; GUID/rank/labels/references/revisions
never enter the identity. No string, unit, number or case normalization occurs.
"""
import hashlib
import json
import re

IDENTITY_VERSION = 'canonical-v1'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _snak(snak, property_id=None):
    if not isinstance(snak, dict) or snak.get('snaktype') not in ('value', 'somevalue', 'novalue'):
        raise ValueError('invalid raw Wikidata snak')
    if not isinstance(snak.get('property'), str) or not re.fullmatch(r'P[1-9]\d*', snak['property']):
        raise ValueError('invalid raw Wikidata property')
    if property_id is not None and snak['property'] != property_id:
        raise ValueError('qualifier property disagrees with its snak')
    if snak['snaktype'] == 'value':
        value = snak.get('datavalue')
        if not isinstance(value, dict) or not isinstance(value.get('type'), str) or 'value' not in value:
            raise ValueError('value snak requires its raw datavalue')
    elif 'datavalue' in snak:
        raise ValueError('non-value snak cannot have a datavalue')
    return {key: value for key, value in snak.items() if key != 'hash'}


def _identity(target, include_qualifiers):
    if not isinstance(target, dict) or not isinstance(target.get('subject_qid'), str) or not re.fullmatch(
            r'Q[1-9]\d*', target['subject_qid']):
        raise ValueError('statement requires its exact subject QID')
    statement = target.get('wikidata_statement')
    if not isinstance(statement, dict):
        raise ValueError('statement requires the complete raw wikidata_statement')
    main = _snak(statement.get('mainsnak'))
    if target.get('pid') != main['property']:
        raise ValueError('pid disagrees with raw mainsnak property')
    identity = {'subject_qid': target['subject_qid'], 'mainsnak': main}
    if include_qualifiers:
        qualifiers = statement.get('qualifiers', {})
        if not isinstance(qualifiers, dict):
            raise ValueError('raw qualifiers must be an object')
        normalized = {}
        for pid, snaks in qualifiers.items():
            if not isinstance(snaks, list):
                raise ValueError('raw qualifier snaks must be an array')
            # Hashes and repeated identical snaks describe occurrences, not extra constraints.
            values = sorted({canonical(_snak(snak, pid)) for snak in snaks})
            if values:
                normalized[pid] = [json.loads(value) for value in values]
        identity['qualifiers'] = normalized
    return hashlib.sha256(canonical(identity).encode('utf-8')).hexdigest()


def statement_identity(target):
    return 'kg:sha256:' + _identity(target, True)


def statement_group_identity(target):
    """Group identical subject/mainsnak values while retaining qualifier variants."""
    return 'kg-spo:sha256:' + _identity(target, False)


def validate_atomic_record(row):
    if not isinstance(row, dict) or {'targets', 'multi_target'} & row.keys() or row.get('source') != 'kb':
        raise ValueError('atomic KG record requires source kb and cannot contain targets or multi_target')
    if row.get('record_uid') != statement_identity(row):
        raise ValueError('atomic KG record_uid disagrees with raw statement identity')
    statement = row['wikidata_statement']
    if (statement.get('type') != 'statement' or not isinstance(row.get('statement_guid'), str)
            or not row['statement_guid'] or row['statement_guid'] != statement.get('id')):
        raise ValueError('statement_guid or type disagrees with raw statement')
    if row.get('rank') not in ('normal', 'preferred', 'deprecated') or row['rank'] != statement.get('rank'):
        raise ValueError('rank disagrees with raw statement')
    if canonical(_display_value(row.get('value'))) != canonical(_raw_value(statement['mainsnak'])):
        raise ValueError('typed value disagrees with raw datavalue')
    qualifiers = row.get('qualifiers', [])
    if not isinstance(qualifiers, list):
        raise ValueError('typed qualifiers must be an array')
    displayed = set()
    for qualifier in qualifiers:
        if not isinstance(qualifier, dict) or not isinstance(qualifier.get('pid'), str):
            raise ValueError('invalid typed qualifier')
        displayed.add((qualifier['pid'], canonical(_display_value(qualifier.get('value')))))
    expected = {(pid, canonical(_raw_value(snak)))
                for pid, snaks in statement.get('qualifiers', {}).items() for snak in snaks}
    if displayed != expected:
        raise ValueError('typed qualifiers disagree with raw qualifiers')


def _display_value(value):
    if not isinstance(value, dict):
        raise ValueError('atomic KG record requires its original typed value')
    if value.get('type') == 'entity':
        identifiers = [value[key] for key in ('id', 'qid') if key in value]
        if not identifiers or any(item != identifiers[0] for item in identifiers):
            raise ValueError('typed entity identifiers disagree')
        return {'type': 'entity', 'id': identifiers[0]}
    return value


def _raw_value(main):
    if main['snaktype'] != 'value':
        return {'type': main['snaktype']}
    else:
        datatype, raw = main['datavalue']['type'], main['datavalue']['value']
        if datatype == 'wikibase-entityid':
            if not isinstance(raw, dict) or not isinstance(raw.get('id'), str):
                raise ValueError('raw entity datavalue requires its exact ID')
            return {'type': 'entity', 'id': raw['id']}
        if datatype == 'string':
            return {'type': 'string', 'text': raw}
        elif datatype in ('quantity', 'monolingualtext', 'globecoordinate') and isinstance(raw, dict):
            return {'type': datatype, **raw}
        elif datatype == 'time' and isinstance(raw, dict):
            return {'type': 'time', **{('calendar' if key == 'calendarmodel' else key): item
                                      for key, item in raw.items()}}
        else:
            raise ValueError('unsupported typed datavalue: ' + datatype)
