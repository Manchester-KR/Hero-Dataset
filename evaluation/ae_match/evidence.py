"""Resolve the cited units and their structural context."""
from score import resolve_citation


def cited_evidence(citations, records, labels=None):
    """Render only cited units, retaining the context needed to interpret them."""
    from naive_rag.prepare import RENDERERS, build_labels

    if not citations:
        return []
    if labels is None:
        labels = build_labels(lambda: (({'source': source}, parent) for source, parent in records.values()))

    documents, seen, evidence = {}, set(), []
    for citation in citations:
        key = resolve_citation(citation, records)
        if key in seen:
            continue
        seen.add(key)
        rid = citation['source_record_id']
        source, parent = records[rid]
        if rid not in documents:
            documents[rid] = (RENDERERS[source](rid, parent, labels) if source == 'kb'
                              else RENDERERS[source](rid, parent))
        document = documents[rid]
        if citation['selector']['unit'] == 'whole_table':
            selected = document['units']
        else:
            selected = [unit for unit in document['units'] if unit['selector'] is not None
                        and resolve_citation({'source_record_id': rid, 'selector': unit['selector']}, records) == key]
        if not selected:
            raise ValueError('citation has no renderable source content: ' + rid)
        context = document['context_text']
        if source == 'info':
            headings = [unit['text'] for unit in document['units'] if unit['metadata']['row_type'] == 'header']
            if headings:
                context += '\nInfobox headings (context only):\n' + '\n'.join(headings)
        evidence.append({'source_type': source,
                         'context': context, 'content': '\n'.join(unit['text'] for unit in selected)})
    return evidence
