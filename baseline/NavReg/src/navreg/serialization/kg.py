"""Deterministic KG statement text and selectors, using only the supplied record."""
import copy
from collections import ChainMap
import json
import re


def _name(identifier, label, names):
    label = label or names.get(identifier)
    return f'{label} ({identifier})' if label and label != identifier else identifier


def _value_text(value, labels):
    kind = value['type']
    if kind == 'entity':
        return _name(value.get('qid') or value['id'], value.get('label'), labels['entities'])
    if kind == 'string':
        return json.dumps(value['text'], ensure_ascii=False)
    if kind == 'monolingualtext':
        return json.dumps(value['text'], ensure_ascii=False) + ' (language=' + value['language'] + ')'
    if kind == 'novalue':
        return 'no value'
    if kind == 'somevalue':
        return 'unknown value'
    if kind == 'globecoordinate':
        return 'coordinates ' + json.dumps({key: val for key, val in value.items() if key != 'type'},
                                           ensure_ascii=False, sort_keys=True)
    if kind == 'time':
        match = re.fullmatch(r'([+-]?\d+)-(\d{2})-(\d{2})(?:T.*)?', value['time'])
        if not match:
            raise ValueError('Invalid KG time: ' + value['time'])
        year, month, day = match.groups()
        year = year.lstrip('+')
        precision = value['precision']
        if type(precision) is not int or not 0 <= precision <= 11:
            raise ValueError('Unsupported KG time precision: ' + str(precision))
        if precision < 9:
            units = ('billion years', 'hundred million years', 'ten million years', 'million years',
                     'hundred thousand years', 'ten thousand years', 'millennium', 'century', 'decade')
            # A coarse timestamp is not an exact year or an inferred calendar interval.
            text = f'{value["time"]} (precision={precision}: {units[precision]})'
        elif precision == 9:
            text = year
        elif precision == 10:
            text = f'{year}-{month}'
        else:
            text = f'{year}-{month}-{day}'
        details = []
        calendar = value.get('calendar') or value.get('calendarmodel')
        if calendar and calendar.rsplit('/', 1)[-1] != 'Q1985727':
            details.append('calendar=' + calendar)
        for key in ('timezone', 'before', 'after'):
            if value.get(key):
                details.append(f'{key}={value[key]}')
        return text + (' [' + '; '.join(details) + ']' if details else '')
    if kind == 'quantity':
        text = value['amount']
        unit = value['unit']
        if unit != '1':
            unit_id = unit.rsplit('/', 1)[-1]
            text += ' ' + _name(unit_id, None, labels['entities'])
        bounds = [f'{key}={value[key]}' for key in ('lowerBound', 'upperBound') if key in value]
        if bounds:
            text += ' [' + '; '.join(bounds) + ']'
        return text
    raise ValueError('Unsupported KG value type: ' + str(kind))


def _snak_value(snak, entity_names):
    if snak['snaktype'] in ('novalue', 'somevalue'):
        return {'type': snak['snaktype']}
    if snak['snaktype'] != 'value':
        raise ValueError('Unsupported KG qualifier snaktype: ' + str(snak['snaktype']))
    data = snak['datavalue']
    value = data['value']
    if data['type'] == 'wikibase-entityid':
        qid = value['id']
        result = {'type': 'entity', 'id': qid, 'qid': qid}
        if entity_names.get(qid):
            result['label'] = entity_names[qid]
        return result
    if data['type'] == 'time':
        result = {'type': 'time', **copy.deepcopy(value)}
        if 'calendarmodel' in result:
            result['calendar'] = result.pop('calendarmodel')
        return result
    if data['type'] == 'quantity':
        return {'type': 'quantity', **copy.deepcopy(value)}
    if data['type'] == 'string':
        return {'type': 'string', 'text': value}
    if data['type'] in ('monolingualtext', 'globecoordinate'):
        return {'type': data['type'], **copy.deepcopy(value)}
    raise ValueError('Unsupported KG qualifier datavalue: ' + str(data['type']))


def _qualifiers(target, labels):
    statement = target.get('wikidata_statement', {})
    if 'qualifiers' not in statement:
        qualifiers = copy.deepcopy(target.get('qualifiers', []))
        return qualifiers, {}, list(dict.fromkeys(item['pid'] for item in qualifiers))
    raw = statement['qualifiers']
    order = statement.get('qualifiers-order', list(raw))
    properties = ChainMap({}, labels['properties'])
    entities = ChainMap({}, labels['entities'])
    # The normalized copy supplies names only; raw snaks determine every value.
    for item in target.get('qualifiers', []):
        if item.get('label'):
            properties.setdefault(item['pid'], item['label'])
        value = item['value']
        if value['type'] == 'entity' and value.get('label'):
            entities.setdefault(value.get('qid') or value['id'], value['label'])
    qualifiers = []
    for pid in dict.fromkeys([*order, *raw]):
        for snak in raw.get(pid, []):
            if snak['property'] != pid:
                raise ValueError('KG qualifier property conflicts with its PID group')
            item = {'pid': pid, 'value': _snak_value(snak, entities)}
            if properties.get(pid):
                item['label'] = properties[pid]
            qualifiers.append(item)
    return qualifiers, copy.deepcopy(raw), list(order)


def validate_atomic_record(source_record_id, record):
    if not isinstance(source_record_id, str) or not re.fullmatch(r'kg:sha256:[0-9a-f]{64}', source_record_id):
        raise ValueError('KG requires a canonical kg:sha256: record ID')
    if not isinstance(record, dict) or 'targets' in record or 'multi_target' in record:
        raise ValueError('KG requires one complete statement per record; legacy targets are not supported')
    if record.get('source') != 'kb' or record.get('record_uid') != source_record_id:
        raise ValueError('KG source or record_uid does not match its canonical ID')
    statement, guid = record.get('wikidata_statement'), record.get('statement_guid')
    if (not isinstance(guid, str) or not guid or not isinstance(statement, dict)
            or not isinstance(statement.get('mainsnak'), dict) or statement.get('id') != guid):
        raise ValueError('KG requires the complete raw statement and matching statement_guid')


def serialize_kg(source_record_id: str, parent: dict, labels: dict | None = None) -> dict:
    """Render one complete statement with its canonical corpus identity."""
    validate_atomic_record(source_record_id, parent)
    labels = labels or {}
    names = {'entities': labels.get('entities', {}), 'properties': labels.get('properties', {})}
    subject = _name(parent['subject_qid'], parent.get('subject_label'), names['entities'])
    relation = _name(parent['pid'], parent.get('property_label'), names['properties'])
    qualifiers, qualifiers_raw, qualifiers_order = _qualifiers(parent, names)
    qualifier_text = '; '.join(
        _name(item['pid'], item.get('label'), names['properties']) + ': '
        + _value_text(item['value'], names) for item in qualifiers) or 'none'
    rank = parent.get('rank', 'unspecified')
    text = '\n'.join([
        'Subject: ' + subject,
        'Relation: ' + relation,
        'Value: ' + _value_text(parent['value'], names),
        'Qualifiers: ' + qualifier_text,
        'Rank: ' + rank,
    ])
    metadata = copy.deepcopy({key: parent[key] for key in (
        'statement_guid', 'subject_qid', 'subject_label', 'pid', 'property_label',
        'value', 'rank', 'rev_id', 'rev_timestamp', 'kb_snapshot') if key in parent})
    metadata['qualifiers'] = copy.deepcopy(qualifiers)
    metadata['qualifiers_raw'] = qualifiers_raw
    metadata['qualifiers_order'] = qualifiers_order
    metadata['references'] = copy.deepcopy(parent.get(
        'references', parent['wikidata_statement'].get('references', [])))
    unit = {'unit_id': source_record_id, 'selector': {'unit': 'statement'},
            'text': text, 'metadata': metadata}
    return {'source_record_id': source_record_id, 'source_type': 'kb',
            'context_text': 'Type: KG', 'units': [unit]}
