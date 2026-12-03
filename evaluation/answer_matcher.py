"""Strict answer-text extraction and normalization; no semantic matching."""
import unicodedata


def answer_text(answer):
    if isinstance(answer, dict):
        return answer.get('text') or answer.get('label') or answer.get('canonical_id') or answer.get('id', '')
    return answer


def normalize_text(text):
    text = unicodedata.normalize('NFC', text).casefold()
    return ' '.join(text.split())
