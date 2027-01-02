from contextlib import nullcontext
import math
import re
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm
import yaml

import comfy.model_management as mm
import comfy.model_prefetch as prefetch
import comfy.ops
import comfy.utils
from comfy.cli_args import args
from comfy.model_state import ModelState
from comfy.ldm.modules.attention import optimized_attention_for_device
from comfy.text_encoders.llama import KVCacheModel, rope_matrix
from comfy.text_encoders.qwen35 import Qwen35, Qwen35Config, Qwen35Transformer
from comfy.text_encoders.tokenizer import tokenizer_from_json


INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
MUSIC_START = 248077
VOCAB = MUSIC_START + 32768
STOPS = (248044, 248046)
THINK_END = 248069
FRAMES_PER_SECOND = 25


class StageSampling(NamedTuple):
    top_k: int
    top_p: float
    temperature: float
    penalty_window: int
    repetition_penalty: float


SAMPLING_DEFAULTS = {
    "plan": StageSampling(30, 0.9, 1.0, 0, 1.0),
    "abc": StageSampling(30, 0.9, 0.7, 100, 1.005),
    "music": StageSampling(100, 0.95, 1.0, 50, 1.2),
}


class AceMusicFlashTokenizer:
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        self.tokenizer_data = {}
        for name in ("lm", "dit"):
            key = f"ace_{name}_tokenizer_json"
            data = tokenizer_data[key]
            if isinstance(data, str):
                data = torch.frombuffer(bytearray(data, "utf-8"), dtype=torch.uint8)
            self.tokenizer_data[key] = data
            setattr(self, name, tokenizer_from_json(data.cpu().numpy().tobytes()))

    def state_dict(self):
        return self.tokenizer_data.copy()

    def decode(self, ids, skip_special_tokens=True):
        return self.lm.decode(ids, skip_special_tokens=skip_special_tokens)

    def tokenize_with_weights(self, text, return_word_ids=False, lyrics="", duration=30.0, seed=0, plan="", use_abc=True, abc="",
                              sampling=None, loop_depth=2, auto_duration=False, **kwargs):
        use_abc = use_abc or bool(abc.strip())
        normalized = "\n".join(line.strip() for line in lyrics.splitlines())
        if not re.sub(r"\[[^\]]*\]", "", normalized).strip():
            normalized = "[Instrumental]"
        user = f"# Caption\n{text.strip()}\n\n# Lyric\n{normalized}\n"[:4096]
        chat = (f"<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n"
                f"<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {str(use_abc).lower()}<|im_end|>\n<|im_start|>assistant\n")
        return dict(chat=chat, caption=text, lyrics=lyrics, duration=duration, seed=seed, plan=plan, use_abc=use_abc, abc=abc, auto_duration=auto_duration,
                    tokenizer=self, sampling=sampling or {}, loop_depth=loop_depth)


class FlashLM(Qwen35Transformer):
    def __init__(self, dtype, device, ops):
        super().__init__(Qwen35Config(vocab_size=VOCAB), device, dtype, ops)
        self.projection = ops.Linear(2048, 2048, bias=False, device=device, dtype=dtype)
        self.initial_state = ops.Embedding(24576, 2048, device=device, dtype=dtype)
        self.scale = nn.Parameter(torch.empty(2048, device=device, dtype=dtype))
        self.decay = nn.Parameter(torch.empty_like(self.scale))
        for module in self.layers.modules():
            if isinstance(module, comfy.ops.MixedPrecisionOp):
                module.comfy_gemv_optimized = True
                if module._combined_linear is not None:
                    module._combined_linear.comfy_gemv_optimized = True

    def init_decode_buffers(self, batch, device, dtype, visits=32):
        hidden, rotation = super().init_decode_buffers(batch, device, dtype)
        # Capture a loop segment together when its weights and per-visit caches fit.
        free = mm.get_free_memory(device) if prefetch.malloc_graph_enabled(device) and not args.disable_cuda_graphs else 0
        group = visits if free > 5 * 1024**3 else 8 if free > 2 * 1024**3 else 1
        return hidden, rotation, group, torch.empty_like(hidden)

    def step(self, tokens, layers, caches, rotary, buffers):
        start = caches[0].index
        dtype = buffers[0].dtype
        device = tokens.device
        length = tokens.shape[1]
        positions = torch.arange(start, start + length, device=device)[None]
        initial = self.initial_state(positions, out_dtype=dtype)
        x = self.embed_tokens(tokens, out_dtype=dtype)
        freqs = rotary[:, :, start:start + length]
        mask = None
        decode = length == 1 and start > 0
        if decode:
            hidden, rotation, _, loop_input = buffers
            hidden.copy_(x)
            rotation.copy_(freqs)
            loop_input.copy_(initial)
            x, freqs, initial = hidden, rotation, loop_input
        elif length > 1:
            mask = x.new_full((length, length), float("-inf")).triu_(1)
        attn = optimized_attention_for_device(device, mask=mask is not None, small_input=True)
        width = buffers[2] if decode else 1
        visits = list(zip(layers, caches))
        groups = [visits[i:i + width] for i in range(0, len(visits), width)]
        whole_loop = width == len(visits)
        modules = [tuple(module for layer, kv in group for module in (layer, kv.storage)) for group in groups]
        if whole_loop:
            modules[0] = tuple(dict.fromkeys((*modules[0], self.projection)))
        queue = prefetch.make_prefetch_queue(modules, device, {"prefetch_dynamic_vbars": True})
        write = anchor = norm = None
        core_starts = range(8, len(visits) - 8, 8)

        def inject(visit):
            nonlocal write, anchor, norm
            first = visit == 8
            if first:
                write = self.projection(x) * comfy.ops.cast_to_input(self.scale, x, copy=False)
                anchor = write.float()
                norm = anchor.square().sum(-1, keepdim=True) + 1e-6
            value = ((initial if first else x) * comfy.ops.cast_to_input(self.decay, x, copy=False)).float()
            x.copy_((value - (value * anchor).sum(-1, keepdim=True) / norm * anchor).to(dtype) + write)
            if visit == core_starts[-1]:
                # cudaMallocAsync must free these temporaries inside the same CUDA graph capture.
                write = anchor = norm = None

        for segment, group in enumerate(groups):
            visit = segment * width
            if not whole_loop and visit in core_starts:
                # The projection and its norm live across separately compiled groups.
                with prefetch.pause_malloc_graph():
                    inject(visit)
            for _, kv in group:
                kv.prepare(length)

            def core():
                for offset, (layer, kv) in enumerate(group):
                    if whole_loop and offset in core_starts:
                        inject(offset)
                    with kv.cast(device):
                        layer(x, mask, freqs, attn, kv)  # Qwen35TransformerBlock writes into x

            # The core visits share weights, but capture different state addresses.
            prefetch.prefetch_queue_pop(queue, device, group[0][1].storage, dtype, core=core, enable_graph=decode, malloc_scope="block")
            for _, kv in group:
                kv.advance(length)
        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")
        return self.norm(x[:, -1:])

    def generate_stage(self, prefix, limit, stage, seed, device, dtype, tokenizer, sampling=None, loop_depth=2):
        music = stage == "music"
        k, p, temperature, window, penalty = sampling or SAMPLING_DEFAULTS[stage]
        k = k if k > 0 else VOCAB
        p = p if p > 0 else 1.0
        layers = list(self.layers[:8]) + list(self.layers[8:16]) * loop_depth + list(self.layers[16:])
        capacity = min(len(prefix) + limit, self.initial_state.num_embeddings)
        if len(prefix) >= capacity:
            raise ValueError("ACE Music Flash prompt exceeds the loop position table")
        state = ModelState()
        cache = KVCacheModel(Qwen35.init_layer_caches(self.config, layers, 1, capacity, device, dtype)).load(state, device)
        try:
            positions = torch.arange(capacity, device=device)[None]
            rotary = rope_matrix(self.compute_freqs_cis(positions, device))
            buffers = self.init_decode_buffers(1, device, dtype, len(layers))
            tokens = torch.tensor([prefix], dtype=torch.long, device=device)
            generator = torch.Generator(device=device).manual_seed(seed)
            if music:
                ids = torch.cat((tokens.new_tensor(STOPS), torch.arange(MUSIC_START, VOCAB, device=device)))
                head = self.embed_tokens(ids, out_dtype=dtype)
            logits = torch.empty((len(ids) if music else STOPS[0] if stage == "abc" else VOCAB,), device=device, dtype=torch.float32)
            history = []
            limit = min(limit, capacity - len(prefix))
            generated = torch.empty((limit,), device=device, dtype=torch.long)
            step_index = torch.zeros((1,), device=device, dtype=torch.long)
            next_token = torch.empty((1, 1), device=device, dtype=torch.long)
            head_input = torch.empty_like(buffers[0])
            penalize = window > 0 and penalty != 1.0
            if penalize:
                window = min(window, limit)
                # The extra count slot pads the window without penalizing a real token.
                recent = torch.full((window,), logits.numel(), device=device, dtype=torch.long)
                counts = torch.zeros((logits.numel() + 1,), device=device, dtype=torch.long)
                scales = logits.new_tensor([penalty ** count if penalty <= 1.0 or count * math.log2(penalty) < 128 else math.inf for count in range(window + 1)])
                one = torch.ones((1,), device=device, dtype=torch.long)

            def sample():
                if music:
                    logits.copy_(F.linear(head_input, head).flatten())
                else:
                    with comfy.ops.CastBiasWeightContext(self.embed_tokens, head_input, offloadable=True) as (weight, _):
                        head_weight = weight[:STOPS[0]] if stage == "abc" else weight
                        logits.copy_(F.linear(head_input, head_weight).flatten())
                if penalize:
                    scale = scales[counts[:-1]]
                    logits.copy_(torch.where(logits < 0, logits * scale, logits / scale))
                if temperature > 0:
                    probs = (logits / temperature).softmax(-1)
                    values, order = probs.sort(descending=True, stable=True)
                    keep = values.cumsum(0)[:k] - values[:k] < p * values.sum()
                    values = values[:k] * keep
                    distribution = probs.new_zeros(VOCAB)
                    rows = ids[order[:k]] if music else order[:k]
                    distribution.scatter_(0, rows, values / values.sum())
                    next_token.copy_(torch.multinomial(distribution, 1, generator=generator).view(1, 1))
                else:
                    token = logits.argmax()
                    next_token.copy_((ids[token] if music else token).view(1, 1))
                generated.index_copy_(0, step_index, next_token.flatten())
                if penalize:
                    slot = step_index % window
                    counts.scatter_add_(0, recent.gather(0, slot), -one)
                    row = torch.where(next_token >= MUSIC_START, next_token - MUSIC_START + len(STOPS), (next_token == STOPS[1]).long()) if music else next_token
                    recent.scatter_(0, slot, row.flatten())
                    counts.scatter_add_(0, row.flatten(), one)
                step_index.add_(1)

            bar = comfy.utils.ProgressBar(limit)
            label = {"plan": "plan", "abc": "ABC score", "music": "music tokens"}[stage]
            with tqdm(total=limit, desc=f"ACE Music Flash {label}", unit="token", disable=not comfy.utils.PROGRESS_BAR_ENABLED) as console:
                for i in range(limit):
                    mm.throw_exception_if_processing_interrupted()
                    with prefetch.malloc_graph_scope(device) if i and prefetch.malloc_graph_enabled(device) else nullcontext():
                        head_input.copy_(self.step(tokens, layers, cache.caches, rotary, buffers))
                        queue = prefetch.make_prefetch_queue([self.embed_tokens], device, {"prefetch_dynamic_vbars": True})
                        prefetch.prefetch_queue_pop(queue, device, self.embed_tokens, dtype, core=sample, enable_graph=True, generator=generator, malloc_scope="head")
                        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="head")
                    tokens = next_token
                    if (i + 1) % 8 == 0 or i + 1 == limit:
                        stopped = False
                        for token in generated[len(history):i + 1].tolist():
                            bar.update(1)
                            console.update(1)
                            if token in STOPS:
                                stopped = True
                                break
                            history.append(token - MUSIC_START + len(STOPS) if music else token)
                            if stage == "plan" and token == THINK_END:
                                stopped = True
                                break
                            if stage == "abc" and "</abc>" in tokenizer.decode(history[-8:], skip_special_tokens=False):
                                stopped = True
                                break
                        if stopped:
                            break
                console.total = console.n
            return [v - len(STOPS) for v in history] if music else history
        finally:
            prefetch.cleanup_prefetch_queues()
            state.release()


class AceMusicFlashTextEncoder(nn.Module):
    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__()
        dtype = torch.bfloat16
        self.dtypes = {dtype}
        operations = model_options.get("custom_operations") or comfy.ops.mixed_precision_ops(compute_dtype=dtype)
        self.lm = FlashLM(dtype, device, operations)
        config = Qwen35Config(hidden_size=1024, intermediate_size=3584)
        self.prompt_encoder = Qwen35Transformer(config, device, dtype, operations)
        self.lyrics_encoder = Qwen35Transformer(config, device, dtype, operations)
        self.execution_device = device

    def get_dynamic_vram__units(self):
        return [self.lm.embed_tokens, self.lm.projection, *self.lm.layers, *self.prompt_encoder.layers, *self.lyrics_encoder.layers], []

    def set_clip_options(self, options):
        self.execution_device = options.get("execution_device", self.execution_device)

    def reset_clip_options(self):
        pass

    def _run_stage(self, tokens, prefix, stage, limit, seed, sampling=None):
        device = torch.device(self.execution_device)
        dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32
        tokenizer = tokens["tokenizer"].lm
        ids = tokenizer.encode(prefix, add_special_tokens=False).ids
        sampling = sampling or tokens.get("sampling", {}).get(stage)
        return self.lm.generate_stage(ids, limit, stage, seed % (2 ** 64), device, dtype, tokenizer, sampling, tokens.get("loop_depth", 2))

    def _plan(self, tokens):
        plan = tokens["plan"].strip()
        chat = tokens["chat"]
        duration = tokens["duration"]
        tok = tokens["tokenizer"]

        def parse_plan(text):
            meta = yaml.safe_load(text.removeprefix("<think>").removesuffix("</think>").strip())
            if not isinstance(meta, dict):
                raise ValueError("Expected a YAML mapping in the ACE Music Flash plan")
            return meta

        duration_line = f"duration: {duration:.15g}"

        def keeps_planned_duration(text):
            # With auto_duration the plan's own length stands when it is a number within the maximum.
            if not tokens.get("auto_duration", False):
                return False
            try:
                planned = parse_plan(text).get("duration")
            except (yaml.YAMLError, ValueError):
                return False
            return isinstance(planned, (int, float)) and not isinstance(planned, bool) and 0 < planned <= duration

        if plan:
            body = plan.removeprefix("<think>").removesuffix("</think>").strip()
            if not keeps_planned_duration(body):
                body = re.sub(r"(?m)^duration:.*$", duration_line, body) if re.search(r"(?m)^duration:", body) else f"{body}\n{duration_line}"
            plan = f"<think>\n{body}\n</think>"
            meta = parse_plan(plan)
        else:
            for attempt in range(5):
                seed = tokens["seed"] + attempt * 1_000_003
                plan = tok.lm.decode(self._run_stage(tokens, chat, "plan", 1024, seed), skip_special_tokens=False)
                field = re.search(r"(?m)^duration:.*$", plan)
                if plan.endswith("</think>") and (field is None or field[0] != duration_line) and not keeps_planned_duration(plan):
                    boundary = field or re.search(r"(?m)^(keyscale|language|timesignature):|</think>", plan)
                    partial = plan[:boundary.start()] + duration_line + "\n"
                    plan = partial + tok.lm.decode(self._run_stage(tokens, chat + partial, "plan", 1024, seed), skip_special_tokens=False)
                try:
                    if not plan.endswith("</think>"):
                        raise ValueError("ACE Music Flash did not finish the plan")
                    meta = parse_plan(plan)
                    break
                except (ValueError, yaml.YAMLError):
                    if attempt == 4:
                        raise
        return plan, meta

    def _abc(self, tokens, plan, limit, sampling=None):
        prefix = tokens["chat"] + plan + "\n<abc>\n"
        ids = self._run_stage(tokens, prefix, "abc", limit, tokens["seed"], sampling)
        score = tokens["tokenizer"].decode(ids, skip_special_tokens=False)
        if "</abc>" in score:
            return score.split("</abc>", 1)[0]
        # Keep complete bars when the score hit its token limit.
        header = re.search(r"(?m)^K:[^\n]*\n", score)
        bar = score.rfind("|")
        return score[:bar + 1] + "\n" if header and bar >= header.end() else ""

    def generate(self, tokens, do_sample=True, max_length=8192, temperature=0.7, top_k=30, top_p=0.9,
                 repetition_penalty=1.005, seed=None, **kwargs):
        if seed is not None:
            tokens = dict(tokens, seed=seed)
        plan, _ = self._plan(tokens)
        abc = tokens.get("sampling", {}).get("abc", SAMPLING_DEFAULTS["abc"])
        score = self._abc(tokens, plan, max_length, abc._replace(top_k=top_k, top_p=top_p, temperature=temperature if do_sample else 0,
                                                                 repetition_penalty=repetition_penalty))
        return tokens["tokenizer"].lm.encode(plan + "\n<abc>\n" + score + "</abc>", add_special_tokens=False).ids

    def encode_token_weights(self, tokens):
        plan, meta = self._plan(tokens)
        prefix = tokens["chat"] + plan
        if tokens["use_abc"]:
            score = tokens["abc"]
            if not score.strip():
                score = self._abc(tokens, plan, 8192)
            if score:
                prefix += "\n<abc>\n" + score + "</abc>"
            else:
                prefix = prefix.replace("use_abc: true<|im_end|>", "use_abc: false<|im_end|>")
        duration = tokens["duration"]
        codes = self._run_stage(tokens, prefix + "\n\n", "music", max(1, math.floor(duration * FRAMES_PER_SECOND)), tokens["seed"] + 1)
        if not codes:
            raise ValueError("ACE Music Flash ended the music sequence before producing audio codes")
        if tokens.get("auto_duration", False):
            # The song ends where the music tokens ended, which the plan decided.
            duration = len(codes) / FRAMES_PER_SECOND
        lyrics = tokens["lyrics"]
        words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
        language = str(meta.get("language") or "").split(",")[0].strip() if words else "zxx"
        if words and language.lower() in ("", "unknown", "und", "zxx", "none", "null", "n/a"):
            language = "en"
        caption = meta.get("caption")
        if not isinstance(caption, str) or caption.strip().lower() in ("", "n/a", "none", "null"):
            caption = tokens["caption"]
        meter = str(meta.get("timesignature") or "N/A").replace("time signature", "").strip()
        prompt = (f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n"
                  f"- bpm: {meta.get('bpm') or 'N/A'}\n- timesignature: {meter}\n- keyscale: {meta.get('keyscale') or 'N/A'}\n"
                  f"- duration: {math.ceil(duration)} seconds\n<|endoftext|>\n")
        lyric = f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n"

        device = torch.device(self.execution_device)
        dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32
        def encode(tower, text, limit):
            ids = tokens["tokenizer"].dit.encode(text, add_special_tokens=False).ids[:limit]
            return tower(torch.tensor([ids], device=device), dtype=dtype)[0]

        return encode(self.prompt_encoder, prompt, 512), None, {
            "lyrics": encode(self.lyrics_encoder, lyric, 2048), "audio_codes": torch.tensor([codes], dtype=torch.long)}
