"""Native-tokenizer packing; only retrieval cell values lose their explicit tail."""
from .serialization.table import _cell_text, _markdown
from .serialization.infobox import _value_text


def _offsets(tokenizer, text):
    return tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)['offset_mapping']


def _fragments(text, tokenizer, token_limit, count):
    """Split oversized structured units on native token boundaries, keeping the source text."""
    if count(text) <= token_limit:
        yield text, 0, len(text)
        return
    spans = _offsets(tokenizer, text)
    first, start = 0, 0
    while first < len(spans):
        stop = min(first + token_limit, len(spans))
        while stop > first:
            end = len(text) if stop == len(spans) else spans[stop][0]
            if end > start and count(text[start:end]) <= token_limit:
                break
            stop -= 1
        if stop == first:
            raise ValueError('cannot fit a single native token into the chunk budget')
        yield text[start:end], start, end
        first, start = stop, end


def chunk_documents(documents, tokenizer, max_tokens, cell_limit=100, overlap_ratio=0.0, passage_prefix=''):
    """Pack structured text, then reuse a suffix from the previous chunk of the same parent."""
    if not 0 <= overlap_ratio < 0.5:
        raise ValueError('chunk overlap ratio must be in [0, 0.5)')
    overlap_target = int(max_tokens * overlap_ratio + 0.5)
    core_budget = max_tokens - overlap_target

    def count(text):
        return len(tokenizer.encode(passage_prefix + text, add_special_tokens=True, verbose=False))

    def body_count(text):
        return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))

    previous_id, previous_body, previous_parent = None, '', None
    for chunk, body in _pack_documents(documents, tokenizer, core_budget, cell_limit, count):
        overlap_count, overlap_chars = 0, 0
        if overlap_target and previous_body and previous_parent == chunk['source_record_id']:
            starts = _offsets(tokenizer, previous_body)[-overlap_target:]
            for start, _ in starts:
                # Retokenizing a suffix beginning inside a word can change its length.
                tail = previous_body[start:]
                tokens = body_count(tail)
                candidate = tail + '\n\n' + chunk['text']
                if 0 < tokens <= overlap_target and count(candidate) <= max_tokens:
                    chunk['text'] = candidate
                    overlap_count = tokens
                    overlap_chars = len(tail)
                    break
        chunk['token_count'] = count(chunk['text'])
        chunk['overlap_from_chunk_id'] = previous_id if overlap_count else None
        chunk['overlap_token_count'] = overlap_count
        chunk['overlap_char_count'] = overlap_chars
        previous_id, previous_parent = chunk['chunk_id'], chunk['source_record_id']
        previous_body = body
        yield chunk


def _pack_documents(documents, tokenizer, max_tokens, cell_limit, count):

    def prefix(value):
        ids = tokenizer.encode(value, add_special_tokens=False, verbose=False)
        if len(ids) <= cell_limit:
            return value, False
        kept = ids[:cell_limit]
        text = tokenizer.decode(kept, skip_special_tokens=False)
        while len(tokenizer.encode(text, add_special_tokens=False, verbose=False)) > cell_limit:
            kept = kept[:-1]
            text = tokenizer.decode(kept, skip_special_tokens=False)
        return text, True

    for document in documents:
        rid, kind = document['source_record_id'], document['source_type']
        number = 0

        def emit(text, coverage, body_start):
            nonlocal number
            for part, start, end in _fragments(text, tokenizer, max_tokens, count):
                chunk = {'chunk_id': f'{rid}#chunk={number}', 'source_record_id': rid,
                         'source_type': kind, 'text': part, 'coverage': coverage}
                if start != 0 or end != len(text):
                    chunk['fragment_char_range'] = [start, end]
                number += 1
                # An unusually long heading can occupy a fragment on its own.
                yield chunk, part[max(0, body_start - start):] or part

        context = document['context_text']
        if kind == 'table':
            # Use original structured cells, never split Markdown on escaped pipes.
            heading = context.rsplit('\n\n', 1)[0]
            rows, coverage = [], []
            def header(columns, meta):
                names = ['source_row_index (locator only)']
                for column in columns:
                    parts = [_markdown(layer[column]) for layer in meta['header'] if layer[column].strip()]
                    names.append(f'C{column}' + (': ' + ' > '.join(parts) if parts else ''))
                return heading + '\n\n| ' + ' | '.join(names) + ' |\n| ' + ' | '.join(['---'] * len(names)) + ' |'
            base = None
            for unit in document['units']:
                meta = unit['metadata']
                cells, truncated = [], []
                for i, cell in enumerate(meta['cells']):
                    value, cut = prefix(_cell_text(cell))
                    cells.append(value)
                    if cut:
                        truncated.append(i)
                def part(columns):
                    return '| ' + ' | '.join([str(meta['row_index'])] + [cells[i] for i in columns]) + ' |'
                def cover(columns):
                    return {'unit_id': unit['unit_id'], 'selector': unit['selector'],
                            'column_indices': columns, 'truncated_columns': [i for i in columns if i in truncated]}
                columns = list(range(len(cells)))
                base = header(columns, meta)
                row = part(columns)
                if count(base + '\n' + row) <= max_tokens:
                    if rows and count(base + '\n' + '\n'.join(rows + [row])) > max_tokens:
                        yield from emit(base + '\n' + '\n'.join(rows), coverage, len(base) + 1)
                        rows, coverage = [], []
                    rows.append(row)
                    coverage.append(cover(columns))
                    continue
                if rows:
                    yield from emit(base + '\n' + '\n'.join(rows), coverage, len(base) + 1)
                    rows, coverage = [], []
                group = []
                for column in columns:
                    candidate = group + [column]
                    if count(header(candidate, meta) + '\n' + part(candidate)) <= max_tokens:
                        group = candidate
                        continue
                    if group:
                        group_head = header(group, meta) + '\n'
                        yield from emit(group_head + part(group), [cover(group)], len(group_head))
                    group = [column]
                    group_head = header(group, meta) + '\n'
                    if count(group_head + part(group)) > max_tokens:
                        yield from emit(group_head + part(group), [cover(group)], len(group_head))
                        group = []
                if group:
                    group_head = header(group, meta) + '\n'
                    yield from emit(group_head + part(group), [cover(group)], len(group_head))
            if rows:
                yield from emit(base + '\n' + '\n'.join(rows), coverage, len(base) + 1)
        else:
            bodies, coverage, active_header = [], [], ''
            base = context + '\n\n'
            for unit in document['units']:
                meta = unit.get('metadata', {})
                if kind == 'info' and meta.get('row_type') == 'header':
                    active_header = unit['text']
                    # Delay the context header until there is a data field below it.
                    continue
                text, cut = unit['text'], False
                if kind == 'info':
                    value, cut = prefix(_value_text(meta, bool(meta.get('field'))))
                    text = (meta['field'] + ':' + (' ' + value if value else '')) if meta.get('field') else value
                if not text:
                    continue
                body = (('Internal section: ' + active_header + '\n') if active_header else '') + text
                item = {'unit_id': unit['unit_id'], 'selector': unit['selector'], 'value_truncated': cut}
                candidate = base + '\n\n'.join(bodies + [body])
                if bodies and count(candidate) > max_tokens:
                    yield from emit(base + '\n\n'.join(bodies), coverage, len(base))
                    bodies, coverage = [], []
                if count(base + body) > max_tokens:
                    yield from emit(base + body, [item], len(base))
                    continue
                bodies.append(body)
                coverage.append(item)
            if bodies:
                yield from emit(base + '\n\n'.join(bodies), coverage, len(base))
