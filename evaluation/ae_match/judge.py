"""Binary evidence judgments and reusable decisions, without telemetry."""
import asyncio
import json
import fcntl
from pathlib import Path

from naive_rag.config import write_json
from naive_rag.generation import GenerationError, make_generator
from score import canonical


def load_judgments(path, context):
    if path is None:
        return {}
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    if (not isinstance(document, dict) or set(document) != {'context', 'decisions'}
            or document['context'] != context or not isinstance(document['decisions'], list)):
        raise ValueError('AE-Match cache belongs to a different context or has invalid structure')
    config = context['judge_config']
    if (not config.get('model_snapshot') or not config.get('judge_version')
            or config.get('status') != 'frozen' or config.get('response_format') != 'strict_binary_label'):
        raise ValueError('AE-Match requires a frozen binary judge configuration')
    labels = config['labels']
    decisions = {}
    for row in document['decisions']:
        if (not isinstance(row, dict) or set(row) != {'cache_key', 'decision'}
                or not isinstance(row['cache_key'], str) or not row['cache_key']
                or not isinstance(row['decision'], str) or row['decision'] not in labels):
            raise ValueError('Binary judgments require only a nonempty cache_key and a valid decision')
        if row['cache_key'] in decisions:
            raise ValueError('Duplicate judgment cache key')
        decisions[row['cache_key']] = row
    return decisions


async def adjudicate(pending, context, cache_path, *, verify_local):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.with_suffix('.lock').open('a') as lock:
        await asyncio.to_thread(fcntl.flock, lock, fcntl.LOCK_EX)
        decisions = load_judgments(cache_path, context) if cache_path.exists() else {}
        pending = [pair for pair in pending if pair['cache_key'] not in decisions]
        if not pending:
            return decisions
        config = context['judge_config']
        await asyncio.to_thread(verify_local, config['generation_config']['generation']['llama_cpp'])
        generator = make_generator(config['generation_config'])
        try:
            for pair in pending:
                key = pair['cache_key']
                messages = [{'role': 'system', 'content': context['judge_prompt']},
                            {'role': 'user', 'content': canonical({k: v for k, v in pair.items() if k != 'cache_key'})}]
                for number in range(config['retries'] + 1):
                    if number:
                        await asyncio.sleep(config['retry_delay_seconds'])
                    retryable = False
                    try:
                        prepared = generator.prepare(messages)
                        response = await asyncio.wait_for(generator.generate(prepared, config['seed'],
                                                                             f'judge/{pair["question_id"]}/{number}'),
                                                          timeout=config['request_timeout_seconds'])
                        if response['status'] != 'completed':
                            raise ValueError('judge_response_incomplete')
                        label = response['final_response_text'].strip()
                        if label not in config['labels']:
                            raise ValueError('judge_response_invalid')
                    except TimeoutError:
                        retryable = True
                    except GenerationError as exc:
                        retryable = exc.retryable
                    except (ValueError, TypeError, KeyError, RuntimeError, OSError):
                        pass
                    else:
                        decisions[key] = {'cache_key': key, 'decision': label}
                        write_json(cache_path, {'context': context, 'decisions': list(decisions.values())})
                    if not retryable:
                        break
        finally:
            await generator.close()
        return decisions
