"""Binary answer-and-evidence judgments and reusable decisions, without telemetry."""
import asyncio
import json
import fcntl
from pathlib import Path

from navreg.config import write_json
from navreg.generation import OpenAIGenerator, GenerationError, make_generator
from score import canonical


def load_judgments(path, context):
    if path is None:
        return {}
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    if (not isinstance(document, dict) or set(document) != {'context', 'decisions'}
            or document['context'] != context or not isinstance(document['decisions'], list)):
        raise ValueError('Answer LLM cache belongs to a different context or has invalid structure')
    config = context['judge_config']
    if (not config.get('model_snapshot') or not config.get('judge_version')
            or config.get('status') != 'frozen' or config.get('response_format') != 'binary_label'):
        raise ValueError('Answer LLM requires a frozen binary judge configuration')
    decisions = {}
    for row in document['decisions']:
        if (not isinstance(row, dict) or set(row) != {'cache_key', 'decision'}
                or not isinstance(row['cache_key'], str) or not row['cache_key']
                or not isinstance(row['decision'], str) or row['decision'] not in ('equivalent', 'different')):
            raise ValueError('Binary judgments require only a nonempty cache_key and an equivalent/different decision')
        if row['cache_key'] in decisions:
            raise ValueError('Duplicate judgment cache key')
        decisions[row['cache_key']] = row
    return decisions


class AnthropicGenerator:
    """Native Messages transport; thinking blocks never enter returned content."""
    def __init__(self, config):
        import os
        import httpx

        key = os.environ.get(config['api_key_env'])
        if not key:
            raise ValueError('set ' + config['api_key_env'] + ' before using the API judge')
        self.config = config
        self.client = httpx.AsyncClient(
            base_url=config['base_url'].rstrip('/') + '/', timeout=None,
            headers={'Authorization': 'Bearer ' + key, 'anthropic-version': '2026-10-21'},
        )

    def prepare(self, messages):
        return messages

    async def generate(self, messages, seed, request_id):
        import httpx

        payload = {'model': self.config['model_id'], 'system': messages[0]['content'],
                   'messages': messages[1:], 'max_tokens': self.config['parameters']['max_output_tokens']}
        try:
            response = await self.client.post('messages', json=payload)
        except httpx.TransportError:
            raise GenerationError('transport_error', retryable=True) from None
        if response.status_code >= 400:
            raise GenerationError('http_' + str(response.status_code),
                                  retryable=response.status_code in (408, 429, 500, 502, 503, 504, 529))
        try:
            body = response.json()
            if not isinstance(body.get('content'), list):
                raise ValueError('invalid message content')
            text = ''.join(block['text'] for block in body['content'] if block.get('type') == 'text')
            stop = body.get('stop_reason')
            return {'final_response_text': text,
                    'status': 'completed' if stop == 'end_turn' else 'refused' if stop == 'refusal' else 'failed'}
        except (ValueError, KeyError, TypeError, AttributeError):
            raise GenerationError('invalid_api_response') from None

    async def close(self):
        await self.client.aclose()


async def adjudicate(pending, context, cache_path):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.with_suffix('.lock').open('a') as lock:
        await asyncio.to_thread(fcntl.flock, lock, fcntl.LOCK_EX)
        decisions = load_judgments(cache_path, context) if cache_path.exists() else {}
        pending = [pair for pair in pending if pair['cache_key'] not in decisions]
        if not pending:
            return decisions
        config = context['judge_config']
        local = config['backend'] == 'local'
        if local:
            generator = make_generator(config['generation_config'])
        elif config['backend'] == 'api' and config['protocol'] == 'openai_responses':
            generator = OpenAIGenerator(config)
        elif config['backend'] == 'api' and config['protocol'] == 'anthropic_messages':
            generator = AnthropicGenerator(config)
        else:
            raise ValueError('Unsupported Answer LLM backend or API protocol')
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
                        response = await asyncio.wait_for(generator.generate(prepared, config.get('seed', 0) if local else None,
                                                                             f'judge/{pair["question_id"]}/{number}'),
                                                          timeout=config['request_timeout_seconds'])
                        if response['status'] != 'completed':
                            raise ValueError('judge_response_incomplete')
                        label = response['final_response_text'].strip()
                        if label == 'uncertain':
                            label = 'different'
                        if label not in ('equivalent', 'different'):
                            raise ValueError('judge_response_invalid')
                        decisions[key] = {'cache_key': key, 'decision': label}
                        write_json(cache_path, {'context': context, 'decisions': list(decisions.values())})
                    except TimeoutError:
                        retryable = True
                    except GenerationError as exc:
                        retryable = exc.retryable
                    except (ValueError, TypeError, KeyError):
                        pass
                    if not retryable:
                        break
        finally:
            await generator.close()
        return decisions
