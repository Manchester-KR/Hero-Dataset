"""Fixed messages and inference adapters; never persist generated thinking."""
import json
from pathlib import Path
import re
from time import perf_counter


def build_messages(
    question: str,
    evidence: str,
    *,
    prompt_dir: str | Path | None = None,
    prompt_files: dict | None = None,
) -> list[dict[str, str]]:
    """Build the same fixed three-shot messages for local and API generation.

    The default templates belong to the source checkout. An installation that
    stores templates elsewhere must pass its template directory explicitly.
    Only the current question, retrieved evidence and three public examples
    enter messages. Example provenance stays local to the asset; this function
    never reads QA pairs, standard answers or evaluation annotations.
    """
    template_dir = (
        Path(prompt_dir)
        if prompt_dir is not None
        else Path(__file__).resolve().parents[2] / "prompts"
    )
    files = prompt_files or {"system_file": template_dir / "system.txt", "user_file": template_dir / "answer.txt", "examples_file": template_dir / "examples.json"}
    system = Path(files["system_file"]).read_text(encoding="utf-8").strip()
    user_template = Path(files["user_file"]).read_text(encoding="utf-8")
    if not system or any(
        user_template.count("{{" + name + "}}") != 1
        for name in ("question", "evidence")
    ):
        raise ValueError("Expected a nonempty system prompt and one placeholder per input")

    def render_user(example_question: str, example_evidence: str) -> str:
        values = {"question": example_question, "evidence": example_evidence}
        # Substitute once so placeholder-like source text remains literal data.
        return re.sub(
            r"\{\{(question|evidence)\}\}",
            lambda match: values[match.group(1)],
            user_template,
        )

    asset = json.loads(Path(files["examples_file"]).read_text(encoding="utf-8"))
    if (
        not isinstance(asset, dict)
        or asset.get("version") != "naive-rag-few-shot-v1"
        or not isinstance(asset.get("examples"), list)
        or len(asset["examples"]) != 3
    ):
        raise ValueError("Expected naive-rag-few-shot-v1 with exactly three examples")

    messages = [{"role": "system", "content": system}]
    example_ids: set[str] = set()
    for example in asset["examples"]:
        if not isinstance(example, dict) or any(
            not isinstance(example.get(name), str) or not example[name].strip()
            for name in ("example_id", "question", "evidence")
        ) or not isinstance(example.get("provenance"), dict):
            raise ValueError("Each example needs an ID, question, evidence and provenance")
        if example["example_id"] in example_ids:
            raise ValueError("Example IDs must be unique")
        example_ids.add(example["example_id"])

        response = example.get("response")
        if not isinstance(response, dict) or set(response) != {"answers", "citations"}:
            raise ValueError("Example responses must contain only answers and citations")
        for name in ("answers", "citations"):
            items = response[name]
            if (
                not isinstance(items, list)
                or not items
                or any(not isinstance(item, str) or not item.strip() for item in items)
                or len(set(items)) != len(items)
            ):
                raise ValueError("Example answers and citations must be nonempty unique strings")
        declarations = re.findall(
            r"^\[([A-Za-z][A-Za-z0-9_]*)\] Citable: (true|false)$",
            example["evidence"],
            flags=re.MULTILINE,
        )
        labels = [label for label, _ in declarations]
        citable = {label for label, visible in declarations if visible == "true"}
        if (
            not labels
            or len(set(labels)) != len(labels)
            or any(not label.startswith("DEMO") for label in labels)
            or not set(response["citations"]).issubset(citable)
        ):
            raise ValueError("Examples must cite distinct declared citable DEMO labels")
        messages.extend(
            [
                {"role": "user", "content": render_user(example["question"], example["evidence"])},
                {"role": "assistant", "content": json.dumps(response, ensure_ascii=False)},
            ]
        )
    messages.append({"role": "user", "content": render_user(question, evidence)})
    return messages


class GenerationError(Exception):
    def __init__(self, code, retryable=False, usage=None):
        super().__init__(code)
        self.retryable = retryable
        self.usage = usage


def unknown_usage(input_tokens=None):
    return {'input_tokens': input_tokens, 'output_tokens': None, 'total_tokens': None,
            'reasoning_tokens': None, 'cached_input_tokens': None}


class _ThinkingBudget:
    """Enforce the reasoning limit before the delimiter and the answer limit after it."""

    def __init__(self, reasoning_tokens, answer_tokens, end_think, eos):
        self.reasoning_tokens = reasoning_tokens
        self.answer_tokens = answer_tokens
        self.end_think = end_think
        self.eos = eos
        self.boundary = None

    def after_token(self, token, generated_count):
        if self.boundary is None:
            if token == self.end_think:
                self.boundary = generated_count
            elif generated_count >= self.reasoning_tokens:
                return 'reasoning_token_limit'
        elif generated_count - self.boundary >= self.answer_tokens and token not in self.eos:
            return 'output_token_limit'
        return None


def _qwen_response(generator, generated, usage, finish_reason):
    if generator.end_think[0] in generated:
        boundary = generated.index(generator.end_think[0]) + 1
        usage['reasoning_tokens'] = boundary
        visible = generated[boundary:]
    elif generator.profile['enable_thinking'] or generator.start_think[0] in generated:
        usage['reasoning_tokens'] = None
        raise GenerationError('reasoning_boundary_missing', usage=usage)
    else:
        usage['reasoning_tokens'] = 0
        visible = generated
    decode_started = perf_counter()
    text = generator.tokenizer.decode(visible, skip_special_tokens=True)
    detokenization_seconds = perf_counter() - decode_started
    return {'final_response_text': text.strip(),
            'usage': usage, 'status': 'completed' if finish_reason == 'stop' else 'failed',
            'metadata': {'model': generator.identity['model'], 'finish_reason': finish_reason,
                         'detokenization_seconds': detokenization_seconds}}


def _qwen_settings(generator, settings):
    mode = settings['profile']
    generator.profile = settings['sampling_profiles'][mode]
    generator.mode = mode
    generator.max_tokens = settings['max_new_tokens_by_mode'][mode]
    generator.input_budget = settings['input_token_budget']
    generator.window = settings['context_window_tokens']
    output_budgets = list(settings['max_new_tokens_by_mode'].values())
    if (any(type(value) is not int or value < 1 for value in [generator.window, generator.input_budget, *output_budgets])
            or generator.window > 262144 or generator.input_budget + max(output_budgets) > generator.window):
        raise ValueError('context budgets must be positive integers with input plus output within the window and native 262144-token limit')
    reasoning_budget = settings.get('reasoning_token_budget')
    if reasoning_budget is not None and (type(reasoning_budget) is not int or reasoning_budget < 1):
        raise ValueError('reasoning_token_budget must be a positive integer')
    generator.reasoning_budget = reasoning_budget if generator.profile['enable_thinking'] else None
    generator.answer_budget = generator.max_tokens - (generator.reasoning_budget or 0)
    if generator.answer_budget < 1:
        raise ValueError('thinking max_new_tokens must leave room for the final answer')


def _qwen_prepare(generator, messages):
    ids = generator.tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                  add_generation_prompt=True, **generator.chat_options)
    if len(ids) > generator.input_budget or len(ids) + generator.max_tokens > generator.window:
        raise ValueError(f'context_overflow: prompt={len(ids)}, input_budget={generator.input_budget}, output_reserve={generator.max_tokens}, window={generator.window}')
    return ids


class OpenAIGenerator:
    """Responses HTTP transport with no hidden retries, tools or conversation state."""
    def __init__(self, config):
        import os
        import httpx
        self.config = config
        key = os.environ.get(config.get('api_key_env', 'OPENAI_API_KEY'))
        if not key:
            raise ValueError('set ' + config.get('api_key_env', 'OPENAI_API_KEY') + ' before using the API backend')
        self.client = httpx.AsyncClient(base_url=config.get('base_url', 'https://api.openai.com/v1').rstrip('/') + '/',
                                        headers={'Authorization': 'Bearer ' + key}, timeout=None)
        self.last_usage = unknown_usage()
        self.identity = {'backend': 'openai_api', 'model': config.get('model_id', config.get('model_snapshot')),
                         'parameters': config.get('parameters', {}), 'budget_check': 'provider_context_limit_no_local_token_estimate'}

    def prepare(self, messages):
        return messages

    async def generate(self, messages, seed, request_id):
        import httpx
        self.last_usage = unknown_usage()
        payload = {'model': self.identity['model'], 'input': messages, **self.config.get('parameters', {}),
                   'tools': [], 'tool_choice': 'none', 'store': False}
        try:
            response = await self.client.post('responses', json=payload)
        except httpx.TransportError:
            raise GenerationError('transport_error', retryable=True) from None
        if response.status_code >= 400:
            raise GenerationError('http_' + str(response.status_code),
                                  retryable=response.status_code in (408, 429, 500, 502, 503, 504))
        try:
            body = response.json()
            raw = body.get('usage') or {}
            usage = {'input_tokens': raw.get('input_tokens'), 'output_tokens': raw.get('output_tokens'),
                     'total_tokens': raw.get('total_tokens'),
                     'reasoning_tokens': (raw.get('output_tokens_details') or {}).get('reasoning_tokens'),
                     'cached_input_tokens': (raw.get('input_tokens_details') or {}).get('cached_tokens')}
            self.last_usage = usage
            parts, refusal = [], False
            for item in body.get('output', []):
                if item.get('type') != 'message':
                    continue
                for content in item.get('content', []):
                    if content.get('type') == 'output_text':
                        parts.append(content['text'])
                    elif content.get('type') == 'refusal':
                        refusal = True
            return {'final_response_text': ''.join(parts), 'usage': usage,
                    'status': 'refused' if refusal else ('completed' if body.get('status') == 'completed' else 'failed'),
                    'metadata': {'response_id': body.get('id'), 'model': body.get('model'),
                                 'provider_status': body.get('status'),
                                 'server_request_id': response.headers.get('x-request-id'),
                                 'temperature': body.get('temperature'), 'top_p': body.get('top_p'),
                                 'max_output_tokens': body.get('max_output_tokens'),
                                 'reasoning_effort': (body.get('reasoning') or {}).get('effort')}}
        except (ValueError, KeyError, TypeError, AttributeError):
            raise GenerationError('invalid_api_response', usage=self.last_usage) from None

    async def close(self):
        await self.client.aclose()


def make_generator(config, *, log_dir=None):
    backend = config['generation']['backend']
    if backend == 'openai_api':
        return OpenAIGenerator(config['generation']['openai_api'])
    if backend == 'llama_cpp':
        from .llama_cpp import LlamaCppGenerator
        return LlamaCppGenerator(config, log_dir=log_dir)
    raise ValueError('unsupported generation backend')
