"""YuE2 score/semantic generation and acoustic prefix conditioning."""

import logging

import torch

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.utils
from comfy.ldm.yue2.model import model_config
from comfy.text_encoders.llama import FixedKV, Llama2_, rope_matrix
from comfy.text_encoders.tokenizer import tokenizer_from_json


EOD = 151643
ABC_START, ABC_END = 151847, 151848
MUSIC_START, MUSIC_END = 151851, 151852
CODEC_OFFSET, CODEC_SIZE = 151853, 32768
CONTEXT = 24576
FRAMES_PER_SECOND = 25
INSTRUCTIONS = {
    "off": "Generate music with codec tokens from the given conditions.",
    "melody": "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.",
    "full": "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.",
}


def distribution(logits, recent, step, phase, temperature, top_p, top_k, repetition_penalty, min_tokens, legacy_off=False):
    scores = logits.clone() if legacy_off else logits.float().clone()
    end = ABC_END if phase == "abc" else MUSIC_END
    allowed = torch.full_like(scores, -torch.inf)
    if phase == "abc":
        allowed[..., :EOD] = 0
    else:
        allowed[..., CODEC_OFFSET:CODEC_OFFSET + CODEC_SIZE] = 0
    allowed[..., end] = 0
    scores += allowed
    if step < min_tokens:
        scores[..., end] = -torch.inf
    if repetition_penalty != 1.0:
        counts = torch.zeros_like(scores)
        counts.scatter_add_(-1, recent, torch.ones_like(recent, dtype=scores.dtype))
        penalty = repetition_penalty ** counts
        scores = torch.where(scores < 0, scores * penalty, scores / penalty)
    if temperature == 0:
        return scores
    scores /= temperature
    threshold = scores.topk(min(top_k, scores.shape[-1])).values[..., -1, None]
    scores.masked_fill_(scores < threshold, -torch.inf)
    if top_p < 1:
        values, indices = scores.sort(descending=True)
        probabilities = values.softmax(-1)
        removed = probabilities.cumsum(-1) - probabilities > top_p
        removed[..., :3 if legacy_off else 1] = False
        values.masked_fill_(removed, -torch.inf)
        scores = values.scatter(-1, indices, values)
    return scores


def chunk_ranges(frames, prefix_tokens, context=CONTEXT):
    size = (context - prefix_tokens - 3) // 2
    if frames < 1 or size < 1:
        raise ValueError("YuE2 needs music tokens and enough context for at least one acoustic frame.")
    return [(start, min(start + size, frames)) for start in range(0, frames, size)]


class YuE2Tokenizer:
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        data = tokenizer_data["yue2_tokenizer_json"]
        if torch.is_tensor(data):
            data = data.numpy().tobytes()
        self.tokenizer_json = data.encode("utf-8") if isinstance(data, str) else data
        self.tokenizer = tokenizer_from_json(data)

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        cot = kwargs.get("cot", "full")
        prompt = f"{INSTRUCTIONS[cot]}\n[Tags]\n{text}\n[Lyrics]\n{kwargs.get('lyrics', '')}\n"
        tokens = {
            "prefix": [EOD] + self.tokenizer.encode(prompt).ids + [ABC_START],
            "negative": [EOD] + self.tokenizer.encode(INSTRUCTIONS[cot]).ids,
            "abc_ids": self.tokenizer.encode(kwargs.get("abc", "")).ids,
            "cot": cot,
            "seed": kwargs.get("seed", 0),
            "max_tokens": kwargs.get("max_tokens", 9000),
            "temperature": kwargs.get("temperature", 1.0),
            "top_p": kwargs.get("top_p", 0.95),
            "top_k": kwargs.get("top_k", 100),
            "repetition_penalty": kwargs.get("repetition_penalty", 1.2),
            "penalty_window": kwargs.get("penalty_window", 100),
            "cfg_scale": kwargs.get("cfg_scale", 1.01 if cot == "off" else 1.0),
        }
        if "audio_codes" in kwargs:
            codes = kwargs["audio_codes"]
            if not all(isinstance(code, int) and 0 <= code < CODEC_SIZE for code in codes):
                raise ValueError(f"YuE2 audio codes must be integers between 0 and {CODEC_SIZE - 1}.")
            tokens["semantic"] = [CODEC_OFFSET + code for code in codes]
        return tokens

    def state_dict(self):
        return {"yue2_tokenizer_json": torch.frombuffer(bytearray(self.tokenizer_json), dtype=torch.uint8)}

    def decode(self, ids, skip_special_tokens=True):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


class YuE2TEModel(torch.nn.Module):
    def __init__(self, device="cpu", dtype=None, model_options={}, config=None):
        super().__init__()
        self.config = model_config(**{"fixed_kv": True, **(config or {})})
        operations = model_options.get("custom_operations", comfy.ops.manual_cast)
        quant = model_options.get("quantization_metadata")
        if quant is not None and "custom_operations" not in model_options:
            load_device = model_options.get("load_device", comfy.model_management.text_encoder_device())
            operations = comfy.ops.mixed_precision_ops(quant, dtype, disabled=comfy.ops.get_disabled_quant_formats(load_device))
        self.model = Llama2_(self.config, device=device, dtype=dtype, ops=operations)
        self.model.prefetch_dynamic_vbars = True
        self.model.graph_dynamic_vbar_blocks = True
        self.dtypes = {dtype}
        self.execution_device = device

    def get_dynamic_vram__units(self):
        units, last_units = self.model.get_dynamic_vram__units()
        # the sampling step is graphed as the embedding's unit
        return [self.model.embed_tokens, *units], last_units

    def set_clip_options(self, options):
        self.execution_device = options.get("execution_device", self.execution_device)

    def reset_clip_options(self):
        pass

    def load_sd(self, state_dict):
        return self.load_state_dict(state_dict, strict=False, assign=getattr(self, "can_assign_sd", False))

    def memory_estimation_function(self, tokens, device=None):
        if not tokens:  # Loading for export without a prompt.
            return 0
        config = self.config
        abc_length = 0 if tokens["cot"] == "off" else len(tokens["abc_ids"])
        prefix_length = len(tokens["prefix"]) + abc_length + 2
        if "semantic" in tokens:
            _, end = chunk_ranges(len(tokens["semantic"]), prefix_length, config.max_position_embeddings)[0]
            length = prefix_length + end + 1
            branches = 1
        else:
            length = min(config.max_position_embeddings, prefix_length + tokens["max_tokens"])
            branches = 1 if tokens["cfg_scale"] == 1.0 else 2
        dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32
        cache = branches * 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * length
        prefill = branches * (length * length + length * (config.intermediate_size * 3 + config.hidden_size * 8))
        return (cache + prefill) * comfy.model_management.dtype_size(dtype)

    def _prefill(self, prefixes, capacity, dtype):
        length = max(map(len, prefixes))
        ids = torch.tensor([[0] * (length - len(prefix)) + prefix for prefix in prefixes], device=self.execution_device, dtype=torch.long)
        mask = positions = None
        if any(len(prefix) != length for prefix in prefixes):
            mask = torch.ones((len(prefixes), capacity), device=self.execution_device, dtype=torch.long)
            for index, prefix in enumerate(prefixes):
                mask[index, :length - len(prefix)] = 0
            positions = mask[:, :length].cumsum(-1).sub_(1).clamp_min_(0)
        cache = self.model.init_kv_cache(len(prefixes), capacity, self.execution_device, dtype)
        output = self.model(ids, attention_mask=mask[:, :length] if mask is not None else None,
                            position_ids=positions, past_key_values=cache, dtype=dtype)
        return self.model.lm_head(output[0][:, -1]), output[2], mask

    def _generate(self, prefix, seed, max_tokens, phase, dtype, negative=None, cfg_scale=1.0, legacy_off=False, **sampling):
        if max(len(prefix), len(negative or [])) + max_tokens > self.config.max_position_embeddings:
            raise ValueError("YuE2 prompt plus generation budget exceeds the model context; reduce the token budget or prompt length.")
        device = self.execution_device
        rng_device = device if torch.device(device).type != "mps" else "cpu"
        generator = torch.Generator(device=rng_device).manual_seed(seed)
        prefixes = [prefix] if cfg_scale == 1.0 else [prefix, negative]
        prefix_length = max(map(len, prefixes))
        logits, cache, mask = self._prefill(prefixes, prefix_length + max_tokens, dtype)
        fixed_kv = isinstance(cache[0], FixedKV)
        positions = torch.tensor([[len(p)] for p in prefixes], device=device, dtype=torch.long)
        # Decoder inputs and rotary tensors must keep their addresses across graph replays.
        decode_buffers = (torch.empty((len(prefixes), 1, self.config.hidden_size), device=device, dtype=dtype),
                          rope_matrix(self.model.compute_freqs_cis(positions, device)))
        history = []
        end = ABC_END if phase == "abc" else MUSIC_END
        progress = comfy.utils.ProgressBar(max_tokens)
        # Sampling stays on the device (EOD is masked in both phases, so it pads the penalty window)
        # and the host reads tokens back in batches instead of syncing on every step.
        penalty_window = sampling.pop("penalty_window")
        recent = torch.full((1, penalty_window), EOD, device=device, dtype=torch.long)
        tokens = torch.empty((max_tokens,), device=device, dtype=torch.long)
        step_index = torch.zeros((), device=device, dtype=torch.long)

        def head():
            guided = logits if cfg_scale == 1.0 else logits[1:] + cfg_scale * (logits[:1] - logits[1:])
            scores = distribution(guided, recent, step, phase, legacy_off=legacy_off, **sampling)
            if sampling["temperature"] == 0:
                next_id = scores.argmax(-1, keepdim=True)
            else:
                probabilities = scores.softmax(-1).to(rng_device)
                next_id = torch.multinomial(probabilities, 1, generator=generator).to(device)
            tokens.index_copy_(0, step_index.view(1), next_id.view(1))
            recent.scatter_(1, (step_index % penalty_window).view(1, 1), next_id)
            step_index.add_(1)
            decode_buffers[0].copy_(self.model.embed_tokens(next_id.expand(len(prefixes), 1), out_dtype=dtype))

        try:
            for step in comfy.utils.model_trange(max_tokens, desc="YuE2 ABC sampling" if phase == "abc" else "YuE2 music sampling", unit="token"):
                comfy.model_management.throw_exception_if_processing_interrupted()
                # Keep decode allocations stable.
                if fixed_kv:
                    comfy.model_prefetch.malloc_graph_begin(device)
                # `step` is baked into the head graph, so capture only once the end token is no longer blocked.
                head_queue = comfy.model_prefetch.make_prefetch_queue([self.model.embed_tokens], device, {"prefetch_dynamic_vbars": self.model.prefetch_dynamic_vbars})
                comfy.model_prefetch.prefetch_queue_pop(head_queue, device, self.model.embed_tokens, dtype, core=head,
                                                        enable_graph=step >= sampling["min_tokens"], generator=generator, malloc_scope="head")
                comfy.model_prefetch.prefetch_queue_pop(head_queue, device, None, malloc_scope="head")
                progress.update_absolute(step + 1)
                output = self.model(None, embeds=decode_buffers[0], past_key_values=cache, dtype=dtype, position_ids=positions,
                                    attention_mask=mask[:, :prefix_length + step + 1] if mask is not None and not fixed_kv else None,
                                    decode_buffers=decode_buffers)
                logits.copy_(self.model.lm_head(output[0][:, -1]))
                cache = output[2]
                del output
                if fixed_kv:
                    comfy.model_prefetch.malloc_graph_end()
                positions.add_(1)
                if (step + 1) % 16 == 0 or step + 1 == max_tokens:
                    for token in tokens[len(history):step + 1].tolist():
                        if token == end:
                            return history, False
                        history.append(token)
        finally:
            # Each phase has different KV buffers and may change the CFG batch size.
            comfy.model_prefetch.cleanup_prefetch_queues()
        logging.warning("YuE2 %s reached its token budget before the end token.", phase)
        return history, True

    def _acoustic_conditioning(self, prefix, tokens, dtype):
        config = self.config
        ranges = chunk_ranges(len(tokens), len(prefix), config.max_position_embeddings)
        total = sum(len(prefix) + end - start + 1 for start, end in ranges)
        # A normal [batch, tokens, features] conditioning tensor, with each layer's KV in features.
        output = torch.empty((1, total, config.num_hidden_layers, 2, config.num_key_value_heads, config.head_dim),
                             device=comfy.model_management.intermediate_device(), dtype=dtype)
        chunks = []
        offset = 0
        for start, end in ranges:
            comfy.model_management.throw_exception_if_processing_interrupted()
            ids = prefix + tokens[start:end] + [MUSIC_END]
            _, cache, _ = self._prefill([ids], len(ids), dtype)
            for index, kv in enumerate(cache):
                if isinstance(kv, FixedKV):
                    key, value = kv.key, kv.value
                else:
                    key, value, _ = kv
                    key, value = key.transpose(1, 2), value.transpose(1, 2)
                output[:, offset:offset + len(ids), index, 0].copy_(key)
                output[:, offset:offset + len(ids), index, 1].copy_(value)
            chunks.append((start, end, offset, offset + len(ids)))
            offset += len(ids)
            del cache
        return output.flatten(2), tuple(chunks)

    def generate(self, tokens, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=0.95, repetition_penalty=1.0, seed=None, **kwargs):
        dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(self.execution_device) else torch.float32
        ids, _ = self._generate(
            tokens["prefix"], tokens["seed"] if seed is None else seed, max_length, "abc", dtype,
            temperature=temperature if do_sample else 0, top_p=top_p, top_k=top_k,
            repetition_penalty=repetition_penalty, penalty_window=tokens.get("penalty_window", 100), min_tokens=min(32, max_length),
        )
        return ids

    def _music_tokens(self, tokens, prefix, dtype):
        if "semantic" in tokens:
            return tokens["semantic"], False
        cot = tokens["cot"]
        negative = tokens["negative"] + ([MUSIC_START] if cot == "off" else [ABC_START] + tokens["abc_ids"] + [ABC_END, MUSIC_START])
        context = self.config.max_position_embeddings
        max_tokens = min(tokens["max_tokens"], context - max(len(prefix), len(negative)))
        # One acoustic frame needs two positions plus three boundary tokens.
        if max_tokens < 1 or len(prefix) + 5 > context:
            raise ValueError("YuE2 prompt leaves no room for music; shorten the style, lyrics, or ABC.")
        if max_tokens < tokens["max_tokens"]:
            logging.info("YuE2 music budget reduced to %d tokens (%.2f seconds) to fit the prompt.", max_tokens, max_tokens / FRAMES_PER_SECOND)
        return self._generate(
            prefix, tokens["seed"], max_tokens, "semantic", dtype,
            negative=negative, cfg_scale=tokens["cfg_scale"], legacy_off=cot == "off",
            temperature=tokens["temperature"], top_p=tokens["top_p"], top_k=tokens["top_k"],
            repetition_penalty=tokens["repetition_penalty"], penalty_window=50,
            min_tokens=min(200, max_tokens),
        )

    def encode_token_weights(self, tokens):
        dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(self.execution_device) else torch.float32
        abc_ids = [] if tokens["cot"] == "off" else tokens["abc_ids"]
        prefix = tokens["prefix"] + abc_ids + [ABC_END, MUSIC_START]
        semantic, semantic_truncated = self._music_tokens(tokens, prefix, dtype)
        conditioning, chunks = self._acoustic_conditioning(prefix, semantic, dtype)
        return conditioning, None, {
            "yue2_chunks": chunks, "yue2_abc_ids": abc_ids, "yue2_frames": len(semantic),
            "yue2_truncated": semantic_truncated,
        }


def layer_count(state_dict, prefix=""):
    """Layers in the checkpoint: 28 for YuE2-3B, more for a model grown in depth."""
    head = prefix + "model.layers."
    layers = {int(k[len(head):].split(".", 1)[0]) for k in state_dict if k.startswith(head)}
    return max(layers) + 1 if layers else None


def te(dtype_llama=None, llama_quantization_metadata=None, num_hidden_layers=None):
    class YuE2TEModel_(YuE2TEModel):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            dtype = comfy.model_management.pick_weight_dtype(dtype_llama, dtype, device)
            if llama_quantization_metadata is not None:
                model_options = {**model_options, "quantization_metadata": llama_quantization_metadata}
            config = None if num_hidden_layers is None else {"num_hidden_layers": num_hidden_layers}
            super().__init__(device=device, dtype=dtype, model_options=model_options, config=config)
    return YuE2TEModel_
