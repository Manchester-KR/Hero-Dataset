"""Map serialized corpus unit IDs and verified selectors to HERO-QA data segments."""
from collections import Counter

from naive_rag.serialization.infobox import field_id


def segment_eligibility(records):
    """Keep known context-only units distinguishable from corrupt ranking IDs."""
    eligible = {}
    for rid, (source, parent) in records.items():
        if source == 'kb':
            eligible[rid] = True
        elif source == 'table':
            for index, row in enumerate(parent['rows']):
                eligible[f'{rid}#row={index}'] = any(cell['text'].strip() for cell in row)
        else:
            occurrences = Counter()
            for position, row in enumerate(parent['rows']):
                field = row.get('field')
                if field:
                    uid = field_id(rid, field, occurrences[field])
                    occurrences[field] += 1  # Include headers and empty values in the coordinates.
                    eligible[uid] = bool(row.get('row_type') == 'normal' and field.strip()
                                         and row.get('value', '').strip())
                elif row.get('row_type') == 'image_caption':
                    eligible[f'{rid}#row={position}'] = False
                else:
                    eligible[f"{rid}#context-row={row['row_idx']}"] = False
    return eligible


def gold_segment_ids(evidence, records, eligible):
    """Resolve already validated question references, expanding whole-table gold."""
    ids = set()
    for item in evidence:
        rid, selector = item['source_record_id'], item['selector']
        unit = selector['unit']
        if unit == 'statement':
            ids.add(rid)
        elif unit == 'table_row':
            ids.add(f"{rid}#row={selector['row_index']}")
        elif unit == 'whole_table':
            ids.update(f'{rid}#row={i}' for i in range(len(records[rid][1]['rows'])))
        elif unit == 'infobox_field':
            ids.add(field_id(rid, selector['field'], selector['field_occurrence']))
        elif unit != 'infobox_row':
            raise ValueError(f'Unknown gold selector: {unit}')
    return sorted(uid for uid in ids if eligible[uid])
