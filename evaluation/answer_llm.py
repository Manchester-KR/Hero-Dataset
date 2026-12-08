"""Joint answer-correctness and cited-evidence judgments with a local/API model."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from score import HERE, canonical, resolve_citation


ANSWER_LLM_REQUEST_TIMEOUT_SECONDS = 60
JUDGE_VERSION = 'hero-answer-evidence-v5-en'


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
        evidence.append({'source_record_id': rid, 'source_type': source, 'selector': citation['selector'],
                         'context': context, 'content': '\n'.join(unit['text'] for unit in selected)})
    return evidence


def api_config(path):
    if path is None:
        raise ValueError('The API Answer LLM backend requires a JSON configuration file')
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    required = {'protocol', 'model_id', 'base_url', 'api_key_env'}
    if (not isinstance(value, dict) or not required <= set(value)
            or set(value) - required - {'max_output_tokens'}):
        raise ValueError('API judge config requires protocol, model_id, base_url, api_key_env and optional max_output_tokens')
    if value['protocol'] not in ('openai_responses', 'anthropic_messages'):
        raise ValueError('Unsupported API judge protocol')
    if not isinstance(value['model_id'], str) or not value['model_id'].strip():
        raise ValueError('API judge model_id must be nonempty text')
    if not isinstance(value['api_key_env'], str) or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', value['api_key_env']):
        raise ValueError('API judge credentials must be supplied through an environment-variable name')
    if not isinstance(value['base_url'], str):
        raise ValueError('API judge base_url must be an HTTPS URL without credentials or query parameters')
    url = urlsplit(value['base_url'])
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('API judge base_url must be an HTTPS URL without credentials or query parameters')
    maximum = value.get('max_output_tokens', 1024)
    if type(maximum) is not int or maximum < 1:
        raise ValueError('API judge max_output_tokens must be a positive integer')
    if value['protocol'] == 'openai_responses' and maximum < 16:
        raise ValueError('Responses API max_output_tokens must be at least 16')
    return {key: value[key] for key in required} | {
        'base_url': value['base_url'].rstrip('/'), 'parameters': {'max_output_tokens': maximum}}


async def evaluate_answer_llm(submissions, assets, output_dir, runtime_path=None, cache_path=None, execute=False,
                              backend='local'):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_path) if cache_path else output_dir / 'answer_llm_cache.json'
    if backend == 'local':
        from naive_rag.config import load_config
        config = load_config(runtime_path)
        config['generation']['backend'] = 'llama_cpp'
        config['generation']['request_timeout_seconds'] = ANSWER_LLM_REQUEST_TIMEOUT_SECONDS
        local = config['generation']['llama_cpp']
        local['profile'] = 'non_thinking'
        reserve = min(16, local['max_new_tokens_by_mode']['non_thinking'],
                      local['context_window_tokens'] - local['input_token_budget'])
        if reserve < 1:
            raise ValueError('Answer LLM requires room for local judge output within the runtime context window')
        local['max_new_tokens_by_mode'] = dict.fromkeys(local['max_new_tokens_by_mode'], reserve)
        judge_config = {'model_snapshot': local['model_id'], 'generation_config': config, 'seed': 0,
                        **{key: config['generation'][key] for key in
                           ('request_timeout_seconds', 'retries', 'retry_delay_seconds')}}
    elif backend == 'api':
        judge_config = api_config(runtime_path)
        judge_config.update(model_snapshot=judge_config['model_id'],
                            request_timeout_seconds=ANSWER_LLM_REQUEST_TIMEOUT_SECONDS,
                            retries=3, retry_delay_seconds=5)
    else:
        raise ValueError('Answer LLM backend must be local or api')
    context = {
        'evaluator_version': JUDGE_VERSION,
        'assets': assets['context'],
        'judge_prompt': (HERE / 'answer_llm_prompt.txt').read_text(encoding='utf-8'),
        'judge_config': {**judge_config, 'judge_version': JUDGE_VERSION, 'status': 'frozen',
                         'backend': backend, 'response_format': 'strict_binary_label'},
    }
    try:
        decisions = {}
        if cache_path.exists():
            from judge import load_judgments
            decisions = load_judgments(cache_path, context)
    except ValueError as exc:
        raise ValueError('Answer LLM cache context differs or is invalid; use a new cache path: ' + str(cache_path)) from exc
    results, pending, source_labels = {}, [], None
    for qid in assets['gold']:
        row = submissions.get(qid)
        if row is None or row.get('status', 'completed') != 'completed':
            results[qid] = {'score': 0, 'decision': 'different'}
            continue
        if 'answer_text' in row:
            text = row['answer_text']
        else:
            labels = [answer if isinstance(answer, str) else
                      answer.get('text') or answer.get('label') or answer.get('canonical_id') or answer.get('id', '')
                      for answer in row.get('answers', [])]
            text = canonical(labels) if labels else ''
        citations = row.get('citations', [])
        if citations and source_labels is None:
            from naive_rag.prepare import build_labels
            source_labels = build_labels(lambda: (({'source': source}, parent)
                                                   for source, parent in assets['records'].values()))
        pair = {'question_id': qid, 'question': assets['samples'][qid]['question'],
                'prediction_text': text,
                'predicted_answers': row.get('answers', []),
                'gold_answer_items': [answer['label'] for answer in assets['samples'][qid]['answers']],
                'cited_evidence': cited_evidence(citations, assets['records'], source_labels)}
        key = hashlib.sha256(canonical({'context': context, 'pair': pair}).encode('utf-8')).hexdigest()
        pending.append({'cache_key': key, **pair})
    unresolved = [pair for pair in pending if decisions.get(pair['cache_key'], {}).get('decision')
                  not in ('equivalent', 'different')]
    if execute and unresolved:
        from judge import adjudicate, load_judgments
        try:
            decisions.update(await adjudicate(unresolved, context, cache_path))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError):
            if cache_path.exists():
                decisions.update(load_judgments(cache_path, context))
    for pair in pending:
        decision = decisions.get(pair['cache_key'], {})
        value = decision.get('decision', 'pending')
        results[pair['question_id']] = {
            'score': 1 if value == 'equivalent' else 0 if value == 'different' else None,
            'decision': value,
        }
    scores = [row['score'] for row in results.values()]
    return {'metric': None if any(value is None for value in scores) else 100 * sum(scores) / len(scores),
            'per_question': results, 'pending_questions': sum(value is None for value in scores), 'context': context}
