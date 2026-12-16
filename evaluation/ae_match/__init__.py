"""Answer Set EM gated by an independent, evidence-only local judgment."""
from pathlib import Path
import hashlib

from answer_matcher import answer_text
from score import canonical
from naive_rag.prepare import build_labels
from .evidence import cited_evidence
from .judge import adjudicate, load_judgments

METRIC = 'AE-Match'
VERSION = 'ae-match-v1'
FORMAT_REMINDER = 'Return only one word in lowercase. Do not explain.'
PROMPT = Path(__file__).with_name('ae_match_judge_prompt.txt')
MODEL_SHA256 = '1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529'


def local_judge_config(runtime_path):
    """Use the pinned Qwen model in non-thinking mode."""
    from naive_rag.config import load_config
    config = load_config(runtime_path)
    config['generation']['backend'] = 'llama_cpp'
    config['generation']['request_timeout_seconds'] = 60
    local = config['generation']['llama_cpp']
    local['profile'] = 'non_thinking'
    reserve = min(16, local['max_new_tokens_by_mode']['non_thinking'],
                  local['context_window_tokens'] - local['input_token_budget'])
    if reserve < 1:
        raise ValueError('AE-Match requires room for local judge output within the runtime context window')
    local['max_new_tokens_by_mode'] = dict.fromkeys(local['max_new_tokens_by_mode'], reserve)
    return {'model_snapshot': local['model_id'], 'generation_config': config, 'seed': 0,
            **{key: config['generation'][key] for key in
               ('request_timeout_seconds', 'retries', 'retry_delay_seconds')}}


def verify_files(local):
    """Verify the downloaded files once before inference, including the chat template."""
    model = Path(local['model_path'])
    tokenizer = Path(local['tokenizer_path'])
    expected = {model: MODEL_SHA256}
    for line in PROMPT.with_name('tokenizer.sha256').read_text().splitlines():
        digest, name = line.split()
        expected[tokenizer / name] = digest
    for path, digest in expected.items():
        with path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
                raise ValueError(f'Unexpected file {path.name}. Check the pinned Qwen revision.')


def context_for(assets, runtime_path):
    config = local_judge_config(runtime_path)
    local = config['generation_config']['generation']['llama_cpp']
    if (local['model_id'] != 'unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M'
            or local['model_revision'] != '4af51b3542f775b0a8e4b310bfb3f17e01c306c9'
            or local['tokenizer_id'] != 'Qwen/Qwen3.8-27B'
            or local['tokenizer_revision'] != '37561816e66b5b9153b1b64c10968c18c1e6f4a0'):
        raise ValueError('AE-Match requires the pinned local Qwen3.8-27B model and tokenizer')
    return {'evaluator_version': VERSION, 'assets': assets['context'],
            'judge_prompt': PROMPT.read_text(encoding='utf-8'),
            'judge_config': {**config, 'judge_version': VERSION, 'status': 'frozen',
                             'backend': 'local', 'response_format': 'strict_binary_label',
                             'labels': ['true', 'false'], 'model_sha256': MODEL_SHA256}}


def make_requests(submissions, assets, results, context):
    labels = None
    requests = {}
    for row in results:
        qid = row['question_id']
        pred = submissions[qid]
        if not row['Answer Set EM']:
            row['evidence_support'], row[METRIC] = 'skipped_em', 0
            continue
        if not pred.get('citations'):
            row['evidence_support'], row[METRIC] = 'no_citations', 0
            continue
        if labels is None:
            labels = build_labels(lambda: (({'source': src}, rec) for src, rec in assets['records'].values()))
        cited = cited_evidence(pred['citations'], assets['records'], labels)
        # Exclude the reference answers, annotated evidence, EM decision and retrieval list.
        pair = {'question_id': qid, 'question': assets['samples'][qid]['question'],
                'predicted_answers': [answer_text(x) for x in pred['answers']],
                'cited_evidence': cited}
        digest = hashlib.sha256(canonical([context, pair]).encode('utf-8')).hexdigest()
        requests[qid] = {'cache_key': digest, **pair}
    return requests


async def evaluate_ae_match(submissions, assets, results, output_dir, runtime_path=None):
    """Extend existing per-question scores. Never treat a failed judge call as false."""
    context = context_for(assets, runtime_path)
    requests = make_requests(submissions, assets, results, context)
    directory = Path(output_dir)
    retry_path = directory / 'ae_match_retry_cache.json'
    retry_context = {**context, 'judge_prompt': context['judge_prompt'] + '\n' + FORMAT_REMINDER}
    # Retry only unresolved requests. Keep both prompts and both caches auditable.
    retries = load_judgments(retry_path, retry_context) if retry_path.exists() else {}
    primary = [req for req in requests.values() if req['cache_key'] not in retries]
    decisions = await adjudicate(primary, context, directory / 'ae_match_cache.json', verify_local=verify_files)
    missing = [req for req in primary if req['cache_key'] not in decisions]
    if missing:
        retries = await adjudicate(missing, retry_context, retry_path, verify_local=verify_files)
    for row in results:
        req = requests.get(row['question_id'])
        if req:
            key = req['cache_key']
            decision = decisions.get(key, retries.get(key, {})).get('decision', 'pending')
            row['support_format_retry'] = key in retries and key not in decisions
            row['evidence_support'] = decision
            row[METRIC] = None if decision == 'pending' else int(decision == 'true')
    pending = sum(row[METRIC] is None for row in results)
    value = None if pending else 100 * sum(row[METRIC] for row in results) / len(results)
    return value, pending, context
