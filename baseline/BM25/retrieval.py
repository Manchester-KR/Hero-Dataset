"""BM25Okapi over the released Hero evidence rendered as text."""

from dataclasses import dataclass
from html import unescape
import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


@dataclass(frozen=True, slots=True)
class Evidence:
    unit_id: str
    record_id: str
    title: str
    text: str
    offset: int
    unit_index: int


def tokenize(text):
    # UniHGKR splits on a literal space, including when scoring questions.
    return text.lower().split(' ')


def render(document, offset):
    """Use the CONVINSE evidence templates with Hero's existing structured serialization."""
    source_type = document['source_type']
    context = document['context_text']
    units = document['units']
    if source_type == 'kb':
        metadata = units[0]['metadata']
        title = metadata.get('subject_label') or metadata['subject_qid']
    else:
        title = unescape(next((line[6:] for line in context.splitlines() if line.startswith('Page: ')), ''))

    last_header = ''
    for index, unit in enumerate(units):
        metadata = unit['metadata']
        if source_type == 'kb':
            components = []
            for line in unit['text'].splitlines():
                key, _, value = line.partition(': ')
                if key in ('Subject', 'Relation', 'Value') or (key == 'Qualifiers' and value != 'none'):
                    components.append(value)
        elif source_type == 'table':
            components = [title]
            for column, cell in enumerate(metadata['cells']):
                header = ' > '.join(layer[column] for layer in metadata['header'] if layer[column].strip())
                components.append(f'{header or f"Column {column + 1}"} is {cell["text"]}')
        else:
            cells = [cell['text'] for cell in metadata['cells']]
            if metadata['row_type'] == 'header' and len(cells) == 1:
                last_header = cells[0]
                continue
            components = [title, last_header, *cells]
        text = ' '.join(', '.join(components).split())
        yield Evidence(unit['unit_id'], document['source_record_id'], title, text, offset, index)


class BM25Retriever:
    def __init__(self, records_path):
        self.path = Path(records_path)
        self.evidences = []
        seen = set()
        with self.path.open('rb') as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                document = json.loads(line)
                record_id = document['source_record_id']
                if record_id in seen:
                    raise ValueError(f'Duplicate source record ID: {record_id}')
                seen.add(record_id)
                self.evidences.extend(render(document, offset))
        if not self.evidences:
            raise ValueError(f'No evidence records in {self.path}')
        self.bm25 = BM25Okapi([tokenize(evidence.text) for evidence in self.evidences])

    def retrieve(self, question, k):
        if k < 1:
            raise ValueError('K must be positive')
        scores = self.bm25.get_scores(tokenize(question))
        indices = np.argsort(scores)[::-1][:k]
        selected = []
        seen_inputs = set()
        for index in indices:
            evidence = self.evidences[index]
            reader_input = (evidence.title, evidence.text)
            if reader_input in seen_inputs:
                continue
            seen_inputs.add(reader_input)
            selected.append((evidence, float(scores[index])))
        return selected

    def units(self, evidences):
        documents = {}
        with self.path.open('rb') as stream:
            for evidence in evidences:
                if evidence.offset not in documents:
                    stream.seek(evidence.offset)
                    documents[evidence.offset] = json.loads(stream.readline())
                document = documents[evidence.offset]
                yield document['source_type'], document['units'][evidence.unit_index]['metadata'], evidence
