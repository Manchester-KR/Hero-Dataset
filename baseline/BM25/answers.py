"""Map the CONVINSE reader's generated string to mentions in retrieved HERO-QA passages."""

from datetime import datetime
import re

from rapidfuzz.distance import Levenshtein


EXISTENTIAL_PREFIXES = (
    'is', 'are', 'was', 'were', 'am', 'be', 'being', 'been', 'did', 'do',
    'does', 'done', 'doing', 'has', 'have', 'had', 'having',
)
WIKIPEDIA_DATES = (
    (re.compile(r'[0-9]+ [A-Z][a-z]* [0-9]{4}'), '%d %B %Y'),
    (re.compile(r'[A-Z][a-z]* [0-9]+, [0-9]{4}'), '%B %d, %Y'),
)
WIKIPEDIA_YEAR = re.compile(r'[0-9]{4}')


def kg_value(value):
    kind = value.get('type')
    if kind == 'entity':
        return value.get('label') or value.get('id')
    for key in ('text', 'time', 'amount', 'value'):
        item = value.get(key)
        if isinstance(item, (str, int, float)) and not isinstance(item, bool):
            return str(item)
    return None


def mentions(source_type, metadata, evidence):
    if source_type == 'kb':
        yield metadata.get('subject_label')
        yield kg_value(metadata['value'])
        for qualifier in metadata['qualifiers']:
            yield kg_value(qualifier['value'])
        return
    # CONVINSE also treats Wikipedia dates and years as answer candidates.
    for pattern, date_format in WIKIPEDIA_DATES:
        for date in pattern.findall(evidence.text):
            try:
                datetime.strptime(date, date_format)
            except ValueError:
                continue
            yield date
    yield from WIKIPEDIA_YEAR.findall(evidence.text)
    if source_type == 'table':
        links = (link for cell in metadata['cells'] for link in cell.get('links', []))
    else:
        links = metadata.get('links', [])
    for link in links:
        if link.get('qid'):
            yield link.get('surface') or link.get('title')
    yield evidence.title


def answer_for_hero(question, generated, units):
    # The public CONVINSE answer adapter ranks "yes" first for existential questions.
    if question.strip().lower().startswith(EXISTENTIAL_PREFIXES):
        return 'yes', 'convinse_existential'
    if not generated:
        return '', 'empty_generation'
    candidates = dict.fromkeys(
        label.strip() for evidence in units for label in mentions(*evidence)
        if isinstance(label, str) and label.strip()
    )
    if not candidates:
        return generated, 'no_linked_candidates'
    return min(candidates, key=lambda label: Levenshtein.distance(generated, label)), 'levenshtein'
