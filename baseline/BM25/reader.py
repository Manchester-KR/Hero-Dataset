"""Inference for the public ConvMix FiD checkpoint on a current T5 runtime."""

from pathlib import Path
import re
from time import perf_counter

import torch
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.t5.modeling_t5 import T5Attention


class FiDCrossAttention(T5Attention):
    def compute_bias(self, query_length, key_length, device=None, past_seen_tokens=0):
        # Current T5 updates its self-attention cache before computing cross-attention.
        # Legacy FiD's bias starts at the first position in the current query.
        query_offset = max(0, past_seen_tokens - query_length)
        return super().compute_bias(query_length, key_length, device, query_offset)


def load_checkpoint(path):
    checkpoint = Path(path)
    weights = torch.load(checkpoint / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    # The original FiD wraps the T5 encoder and its blocks for training.
    # Our inference loop supplies the same concatenated encoder states explicitly.
    t5_weights = {}
    for key, tensor in weights.items():
        key = key.replace('encoder.encoder.', 'encoder.', 1) if key.startswith('encoder.encoder.') else key
        key = re.sub(r'^(encoder\.block\.\d+)\.module\.', r'\1.', key)
        t5_weights[key] = tensor
    config = T5Config.from_pretrained(checkpoint, local_files_only=True, attn_implementation='eager')
    model = T5ForConditionalGeneration(config)
    # Transformers 3.0.2 learned a relative-position bias in decoder cross-attention.
    # Current T5 omits it, so restore it before strictly loading the full FiD state dict.
    cross_bias_key = 'decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight'
    if cross_bias_key in t5_weights:
        cross_layer = model.decoder.block[0].layer[1]
        cross_layer.EncDecAttention = FiDCrossAttention(
            cross_layer.EncDecAttention.config, has_relative_attention_bias=True,
            layer_idx=0, is_causal=False,
        )
    model.load_state_dict(t5_weights, strict=True)
    return model


class FiDReader:
    def __init__(self, checkpoint, tokenizer, device, max_input_tokens, encoder_batch_size):
        self.device = torch.device(device)
        self.tokenizer = T5Tokenizer.from_pretrained(tokenizer)
        self.model = load_checkpoint(checkpoint).to(self.device).eval()
        self.max_input_tokens = max_input_tokens
        self.encoder_batch_size = encoder_batch_size

    @torch.inference_mode()
    def generate(self, question, evidences):
        passages = [f'question: {question} title: {evidence.title} context: {evidence.text}'
                    for evidence in evidences]
        features = self.tokenizer(passages, truncation=False, verbose=False)['input_ids']
        truncated_count = sum(len(ids) > self.max_input_tokens for ids in features)
        inputs = self.tokenizer(passages, padding='max_length', truncation=True,
                                max_length=self.max_input_tokens, return_tensors='pt')
        input_tokens = int(inputs.attention_mask.sum().item())
        inputs = inputs.to(self.device)
        attention_mask = inputs.attention_mask.reshape(1, -1)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

        encoder_states = []
        model_started = perf_counter()
        for offset in range(0, len(passages), self.encoder_batch_size):
            batch = {name: values[offset:offset + self.encoder_batch_size] for name, values in inputs.items()}
            hidden = self.model.encoder(**batch, return_dict=True).last_hidden_state
            encoder_states.append(hidden.flatten(0, 1).unsqueeze(0))

        # Each passage has its own encoder positions. The decoder cross-attends to all passages.
        encoder_outputs = BaseModelOutput(last_hidden_state=torch.cat(encoder_states, dim=1))
        output_ids = self.model.generate(
            encoder_outputs=encoder_outputs, attention_mask=attention_mask,
            do_sample=False, num_beams=1, max_length=50,
        )
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        model_finished = perf_counter()
        answer = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        detokenization_seconds = perf_counter() - model_finished
        model_compute_seconds = model_finished - model_started
        # The first decoder ID is the supplied T5 start token, not generated output.
        output_tokens = int(output_ids.shape[-1] - 1)
        return answer.strip(), {
            'encoded_evidence_count': len(passages),
            'truncated_evidence_count': truncated_count,
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'total_tokens': input_tokens + output_tokens,
            'calls': 1,
            'model_compute_seconds': model_compute_seconds,
            'detokenization_seconds': detokenization_seconds,
            'generation_seconds': model_compute_seconds + detokenization_seconds,
        }
