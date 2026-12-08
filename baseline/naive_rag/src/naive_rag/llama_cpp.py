"""Run the local Q8_0 llama.cpp worker with Naive RAG's Qwen tokenizer and sampling."""

import asyncio
from array import array
import os
from pathlib import Path
import select
import subprocess
import threading
import time

from .generation import GenerationError, _ThinkingBudget, _qwen_response, _qwen_settings, _qwen_prepare, unknown_usage


class LlamaCppGenerator:
    def __init__(self, config, log_dir=None):
        import torch
        from transformers import AutoTokenizer, GenerationConfig, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

        generation = config['generation']
        local = generation.get('llama_cpp', {})
        for key in ('worker', 'model_path', 'backend_dir', 'cuda_library_path', 'toolchain_library_path', 'model_revision', 'tokenizer_path'):
            if not local.get(key):
                raise ValueError(f'set generation.llama_cpp.{key} for the llama.cpp backend')
        _qwen_settings(self, local)
        if self.window != 262144:
            raise ValueError('the Q8_0 worker is built for the 262144-token context')
        if not self.profile['do_sample'] or self.profile['min_p'] != 0 or self.profile['repetition_penalty'] != 1:
            raise ValueError('the llama.cpp worker requires sampling, min_p=0, and repetition_penalty=1')
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('llama.cpp generation requires exactly one visible CUDA GPU')

        self.tokenizer = AutoTokenizer.from_pretrained(local['tokenizer_path'], local_files_only=True)
        self.chat_options = {key: self.profile[key] for key in ('enable_thinking','preserve_thinking','reasoning_effort')
                             if key in self.profile}
        self.start_think = self.tokenizer.encode('<think>', add_special_tokens=False)
        self.end_think = self.tokenizer.encode('</think>', add_special_tokens=False)
        if len(self.start_think) != 1 or len(self.end_think) != 1:
            raise ValueError('Qwen requires native single-token think delimiters')
        eos = GenerationConfig.from_pretrained(local['tokenizer_path'], local_files_only=True).eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.processors = (TemperatureLogitsWarper(self.profile['temperature']),
                           TopKLogitsWarper(self.profile['top_k']), TopPLogitsWarper(self.profile['top_p']))
        self.timeout = generation['request_timeout_seconds']
        self.lock = asyncio.Lock()
        self.last_usage = unknown_usage()
        self.last_timings = {}
        self.child = None
        self.log = Path(log_dir)/'llama-cpp.log' if log_dir else None
        micro_batch = local.get('micro_batch_size', 512)
        last_logits_only = local.get('last_logits_only',False)
        self.command = [local['worker'],local['model_path'],local['backend_dir'],str(micro_batch),
                        str(int(last_logits_only))]
        libraries = ':'.join(local[key] for key in ('backend_dir','cuda_library_path','toolchain_library_path'))
        self.environment = {**os.environ,'LD_LIBRARY_PATH':libraries,'GGML_CUDA_PDL':'0'}
        self.model_loads = 0
        self.identity = {
            'backend':'llama_cpp', 'version':'b13006', 'model':local['model_id'],
            'revision':local['model_revision'], 'tokenizer_revision':local['tokenizer_revision'], 'sampling':self.profile,
            'context_window_tokens':self.window, 'input_token_budget':self.input_budget, 'max_new_tokens':self.max_tokens,
            'reasoning_token_budget':self.reasoning_budget or 0, 'final_answer_token_budget':self.answer_budget,
            'device':'cuda:0', 'kv_cache_dtype':'q8_0', 'weight_format':'GGUF UD-Q4_K_M',
            'linear_attention': {'backend':'ggml-cuda'}, 'micro_batch_size':micro_batch,
            'last_logits_only':last_logits_only,
            'presence_penalty_scope':'generated_tokens_only', 'input_modality':'text',
        }
        self._start_worker(time.monotonic()+180, threading.Event())

    def prepare(self, messages):
        return _qwen_prepare(self, messages)

    def _start_worker(self, deadline, stop):
        log = self.log.open('ab') if self.log else None
        try:
            self.child = subprocess.Popen(self.command, env=self.environment,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        finally:
            if log:
                log.close()
        self.read_buffer = bytearray()
        started = time.monotonic()
        try:
            self.vocab_size = self._header('READY', deadline, stop)
        except BaseException:
            self._close_worker()
            raise
        self.model_loads += 1
        self.worker_load_seconds = time.monotonic()-started

    def _close_worker(self):
        if self.child is None:
            return
        if self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
        self.child.stdin.close()
        self.child.stdout.close()
        self.child = None

    def _read_more(self, deadline, stop):
        fd = self.child.stdout.fileno()
        while not stop.is_set():
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                break
            if select.select([fd],[],[],min(0.1,remaining))[0]:
                chunk = os.read(fd,65536)
                if not chunk:
                    raise RuntimeError('llama.cpp worker terminated; see llama-cpp.log')
                self.read_buffer.extend(chunk)
                return
        raise TimeoutError('request_timeout')

    def _header(self, tag, deadline, stop):
        while b'\n' not in self.read_buffer:
            self._read_more(deadline,stop)
        line,_,self.read_buffer = self.read_buffer.partition(b'\n')
        name, number = line.decode('ascii').split()
        if name != tag:
            raise RuntimeError(f'unexpected llama.cpp reply {name!r}')
        return int(number)

    def _forward(self, tokens, expected, reset, deadline, stop):
        import torch

        action = 'PREFILL' if reset else 'DECODE'
        self.child.stdin.write(f'{action} {len(tokens)}\n'.encode('ascii'))
        self.child.stdin.write(array('i',tokens).tobytes())
        self.child.stdin.flush()
        if self._header('LOGITS',deadline,stop) != expected:
            raise RuntimeError('llama.cpp did not cache the expected number of tokens')
        count = self.vocab_size*4
        while len(self.read_buffer)<count:
            self._read_more(deadline,stop)
        payload = self.read_buffer[:count]
        del self.read_buffer[:count]
        return torch.frombuffer(payload,dtype=torch.float32).view(1,-1).to('cuda')

    def _generate(self, ids, seed, stop, deadline):
        import torch

        if self.child is None:
            self._start_worker(deadline,stop)
        budget = (_ThinkingBudget(self.reasoning_budget,self.answer_budget,self.end_think[0],self.eos)
                  if self.reasoning_budget is not None else None)
        generated = []
        seen = set()
        torch.manual_seed(seed)
        start = time.monotonic()
        with torch.inference_mode():
            scores = self._forward(ids,len(ids),True,deadline,stop)
            prefill = time.monotonic()
            for step in range(self.max_tokens):
                if self.profile['presence_penalty'] and seen:
                    scores[0, sorted(seen)] -= self.profile['presence_penalty']
                for process in self.processors:
                    scores = process(None,scores)
                token = torch.multinomial(scores.softmax(dim=-1),1).item()
                generated.append(token)
                seen.add(token)
                self.last_usage.update(output_tokens=len(generated),total_tokens=len(ids)+len(generated),
                                       cached_input_tokens=0,observed_output_tokens=len(generated))
                error = budget.after_token(token,len(generated)) if budget else None
                if error:
                    self.last_usage['reasoning_tokens'] = budget.boundary or len(generated)
                    raise GenerationError(error,usage=self.last_usage)
                if token in self.eos or len(generated)==self.max_tokens:
                    break
                scores=self._forward([token],len(ids)+step+1,False,deadline,stop)
        finished = time.monotonic()
        model_compute_seconds = finished - start
        self.last_timings = {'prefill_seconds': prefill - start, 'decode_seconds': finished - prefill,
                             'model_compute_seconds': model_compute_seconds}
        finish_reason='stop' if generated[-1] in self.eos else 'length'
        response=_qwen_response(self,generated,self.last_usage,finish_reason)
        response['metadata'].update(self.last_timings,worker_model_loads=self.model_loads)
        response['generation_seconds'] = model_compute_seconds + response['metadata']['detokenization_seconds']
        return response

    async def generate(self, ids, seed, request_id):
        async with self.lock:
            self.last_usage=unknown_usage(len(ids))
            stop=threading.Event()
            worker=asyncio.create_task(asyncio.to_thread(self._generate,ids,seed,stop,time.monotonic()+self.timeout))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                stop.set()
                try:
                    await asyncio.shield(worker)
                except Exception:
                    pass
                self._close_worker()
                raise
            except GenerationError:
                raise
            except TimeoutError:
                self._close_worker()
                raise
            except Exception as error:
                self._close_worker()
                raise GenerationError('llama_cpp_worker_error',usage=self.last_usage) from error

    async def close(self):
        async with self.lock:
            await asyncio.to_thread(self._close_worker)
