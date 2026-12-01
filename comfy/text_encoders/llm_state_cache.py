"""Reuse a hybrid (attention + DeltaNet) LLM's prompt state across TextGenerate calls without a wired model state.

Each cached conversation is a comfy.model_state.ModelState owned by the text encoder, so all of them share its one
managed KV model: the active one is resident (dynamic VRAM), loading another copies the previous one to the CPU. A new
prompt takes the entry with the longest common token prefix, resumes from the latest DeltaNet checkpoint inside it (a
recurrent state can't be truncated; the attention KV is cut back by moving its index), and prefills the rest in
batched segments that end on message boundaries, where it takes the next checkpoints. Image positions get ids from a
hash of the image, so image prompts match too. A prompt that matches only another conversation's system message forks
a copy of it rather than cutting that conversation back.

Past COMFY_LLM_STATE_CACHE_GB of CPU copies, or MAX_ENTRIES conversations, the least recently used is forgotten.

COMFY_LLM_PREFIX_CACHE: off (default) | on, the default of TextGenerate's prefix_cache input. It needs the checkpoint's
MTP head and an mtp setting other than off, and stays off where attention decodes another way than through the bf16
FixedKVCache (comfy-kitchen attention, e.g. --use-ck-attention, or a checkpoint's own attention method): Int8FixedKVCache
can't continue a prefill from a prefix, and the generic decode attention gave run-to-run different output on resumed
calls.
"""
import contextlib
import hashlib
import json
import logging
import os
import weakref

import torch

import comfy.model_state

MODE = os.environ.get("COMFY_LLM_PREFIX_CACHE", "off")
if MODE not in ("on", "off"):
    logging.warning("llm state cache: unknown COMFY_LLM_PREFIX_CACHE=%r, treating it as off", MODE)
try:
    BUDGET = int(float(os.environ.get("COMFY_LLM_STATE_CACHE_GB", "16")) * 2**30)
except (ValueError, OverflowError):
    logging.warning("llm state cache: ignoring COMFY_LLM_STATE_CACHE_GB=%r", os.environ["COMFY_LLM_STATE_CACHE_GB"])
    BUDGET = 16 * 2**30
MAX_ENTRIES = 4
HEADROOM = 8192  # capacity beyond this call, for later turns
CKPT_RECENT = 3  # checkpoints kept besides the system message's: typically the last message boundary, the prompt's end and the reply's
MSG_END = (248046, 198)  # "<|im_end|>\n" in the Qwen3.5 vocab: a checkpoint may sit after it
MIN_SUFFIX = 9  # segments of llama.SPEC_ROWS (8) or fewer tokens would take the decode/verify paths
ROUND = 4096

stats = {}
_entries = []  # cached conversations, most recently used last
_tick = [0]
_call = [None]  # the running TextGenerate node's mode; None outside one (direct callers never use the cache)
_current = {}
_warned = []  # the off warning was logged


def enabled():
    return _call[0] == "on"


def supported(model):
    """Whether every attention layer, the MTP head's included, decodes through the plain bf16 KV cache the cache
    continues from: no attention method set on it and no comfy-kitchen attention (the conditions of
    GatedAttention.kv_cache_type and of the attend() branch in GatedAttention.forward)."""
    import comfy.model_management
    layers = list(model.model.layers) + (list(model.mtp.layers) if model.mtp is not None else [])
    methods = [layer.self_attn.comfy_attention.method for layer in layers if hasattr(layer, "self_attn")]
    if not comfy.model_management.comfy_kitchen_attention_enabled() and all(m is None for m in methods):
        return True
    if not _warned:
        _warned.append(True)
        logging.warning("llm state cache: off, because attention uses comfy-kitchen or a set attention method")
    return False


@contextlib.contextmanager
def call_mode(mode):
    """The cache mode for one TextGenerate call; None follows COMFY_LLM_PREFIX_CACHE."""
    _call[0] = mode or MODE
    stats.clear()
    try:
        yield
    finally:
        _call[0] = None


class _Entry:
    """One conversation: a ModelState, the ids its KV holds, and DeltaNet checkpoints {position: {layer: (conv,
    recurrent)}} on the CPU."""

    def __init__(self, model, key, state, capacity):
        self.model = weakref.ref(model, _forget_dead)
        self.key = key  # the text encoder's weight patches (LoRA), device and dtype the KV was computed with
        self.state = state
        self.capacity = capacity
        self.ids = []
        self.checkpoints = {}
        self.used = 0

    def nbytes(self):
        """CPU bytes held: checkpoints, and the state's copy unless it is the resident one."""
        n = sum(c.nbytes + r.nbytes for st in self.checkpoints.values() for c, r in st.values())
        if self.state.tensors is not None:
            n += sum(t.nbytes for t in self.state.tensors.values())
        return n


def _forget_dead(_ref):
    """A text encoder was freed: nothing can match its entries again."""
    _entries[:] = [e for e in _entries if e.model() is not None]


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _best(model, key, ids):
    """(entry, checkpoint position) with the most reusable tokens, the most recently used on a tie, or (None, 0)."""
    best, best_pos = None, 0
    limit = len(ids) - MIN_SUFFIX
    for e in reversed(_entries):
        if e.model() is not model or e.key != key:
            continue
        lcp = _lcp(ids, e.ids)
        usable = [p for p in e.checkpoints if p <= min(lcp, limit)]
        if usable and max(usable) > best_pos:
            best, best_pos = e, max(usable)
    return best, best_pos


@contextlib.contextmanager
def _cast(model, kvs, device):
    """Device views of these caches' tensors outside a forward (their storage streams through a prefetch queue)."""
    import comfy.model_prefetch
    kvs = [kv for kv in kvs if kv.storage is not None]
    if not kvs:
        yield
        return
    storages = tuple(kv.storage for kv in kvs)
    queue = comfy.model_prefetch.make_prefetch_queue([storages], device, {"prefetch_dynamic_vbars": model.model.prefetch_dynamic_vbars})
    try:
        with contextlib.ExitStack() as casts:
            comfy.model_prefetch.prefetch_queue_pop(queue, device, storages, core=lambda: [casts.enter_context(kv.cast(device)) for kv in kvs])
            yield
    finally:
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None)


def _linear(kvm):
    from .qwen35 import LinearKV
    return {i: kv for i, kv in enumerate(kvm.caches) if isinstance(kv, LinearKV)}


def _snapshot(model, kvm, device):
    lin = _linear(kvm)
    with _cast(model, lin.values(), device):
        return {i: (kv.conv_state.to("cpu", copy=True), kv.recurrent_state.to("cpu", copy=True)) for i, kv in lin.items()}


def _restore_linear(model, kvm, states, device):
    lin = _linear(kvm)
    with _cast(model, lin.values(), device):
        for i, (c, r) in states.items():
            lin[i].conv_state.copy_(c)
            lin[i].recurrent_state.copy_(r)


def _set_index(kvm, n):
    """Every layer at index n with no step in flight (slots from n on are masked by the next prepare); the MTP layer's
    cache starts empty, as on a fresh generate."""
    from .qwen35 import LinearKV
    for i, kv in enumerate(kvm.caches + kvm.extra_caches):
        index = n if i < len(kvm.caches) else 0
        if isinstance(kv, LinearKV):
            kv.restore_state({"index": index, "uncommitted": 0, "parity": kv.ctl_tracker["parity"], "path": None})
            kv.ctl_tracker["tree"] = None
        else:
            kv.restore_state({"index": index})
            kv.tracker["tree"] = None


def _capacity(need):
    return (need + HEADROOM + ROUND - 1) // ROUND * ROUND


def _padded(tensors, like_sd):
    """CPU tensors shaped like like_sd: equal shapes pass through, attention caches (capacity on dim 2) are copied
    into zeros of the new capacity."""
    out = {}
    for name, like in like_sd.items():
        t = tensors[name]
        if tuple(t.shape) == tuple(like.shape):
            out[name] = t
        else:
            out[name] = torch.zeros(like.shape, dtype=like.dtype)
            n = min(t.shape[2], like.shape[2])
            out[name][:, :, :n] = t[:, :, :n]
    return out


def _drop(entry):
    entry.state.release()
    _entries.remove(entry)


def _enforce_budget(keep):
    """Forget the least recently used conversations past the CPU budget or the entry count."""
    held = sorted(_entries, key=lambda e: e.used)
    total = sum(e.nbytes() for e in held)
    for e in held:
        if total <= BUDGET and len(_entries) <= MAX_ENTRIES:
            break
        if e is not keep:
            total -= e.nbytes()
            _drop(e)


def _take(model, owner, ids, need, device, dtype):
    """(entry, loaded cache model, prefix length) for this prompt."""
    key = (owner.patches_uuid, str(device), dtype)
    entry, n = _best(model, key, ids)
    if entry is None:
        state = comfy.model_state.ModelState()
        state.owner = owner
        entry = _Entry(model, key, state, _capacity(need))
    else:
        _entries.remove(entry)
        entry.state.owner = owner
        if n < len(entry.ids) and n <= _shared_start(ids):
            # only another conversation's system message matches: fork a copy and leave that one whole
            _entries.append(entry)
            fork = _Entry(model, key, entry.state.copy(), entry.capacity)
            fork.checkpoints = {n: entry.checkpoints[n]}
            entry, stats["fork"] = fork, True
        if entry.capacity < need:
            entry.state.flush()
            capacity = _capacity(need)
            grown = comfy.model_state.ModelState(_padded(entry.state.tensors, model.init_kv_cache(1, capacity, device, dtype, mtp=True).state_dict()))
            grown.owner = owner
            entry.state.release()
            entry.state, entry.capacity, stats["grow"] = grown, capacity, True
    kvm = model.init_kv_cache(1, entry.capacity, device, dtype, mtp=True).load(entry.state, device)
    for e in _entries:
        if e.state.tensors is not None:
            e.state.release()  # a copied-out entry would otherwise keep a replaced KV model alive
    try:
        if n:
            _restore_linear(model, kvm, entry.checkpoints[n], device)
    except BaseException:
        _keep(entry, entry.ids)
        raise
    _set_index(kvm, n)
    entry.checkpoints = {p: st for p, st in entry.checkpoints.items() if p <= n}
    entry.ids = list(ids[:n])
    return entry, kvm, n


def _boundaries(ids):
    return [j for j in range(2, len(ids) + 1) if ids[j - 2] == MSG_END[0] and ids[j - 1] == MSG_END[1]]


def _shared_start(ids):
    """The end of the system message (the first message boundary), where a conversation's shared start ends."""
    ends = _boundaries(ids)
    return ends[0] if ends else 0


def _checkpoint_positions(ids, start):
    """Segment ends inside the prompt: the system message's end and the last message boundary, each leaving a segment
    of at least MIN_SUFFIX (the retention in _keep keeps these, the prompt's end and the reply's)."""
    ends = [p for p in _boundaries(ids) if len(ids) - p >= MIN_SUFFIX]
    out, prev = [], start
    for pos in sorted(set(ends[:1] + ends[-1:])):
        if pos - prev >= MIN_SUFFIX:
            out.append(pos)
            prev = pos
    return out


def prompt_ids(tokens, embeds_info, seq_len):
    """Cache ids for one prompt, one per embed position: the token ids, and for each image span a key per position
    made from a hash of the image. None when the prompt holds anything else (video, audio, raw embeddings) or the
    spans don't line up."""
    spans = iter(embeds_info)
    out = []
    for t in tokens:
        if isinstance(t, int):
            out.append(t)
            continue
        if not isinstance(t, dict) or t.get("type") != "image" or not torch.is_tensor(t.get("data")):
            return None
        info = next(spans, None)
        if info is None or info.get("type") != "image" or info.get("index") != len(out):
            return None
        digest = _image_digest(t["data"])
        out.extend((digest, k) for k in range(info["size"]))
    if next(spans, None) is not None or len(out) != seq_len:
        return None
    return out


def _image_digest(image):
    data = image.detach().to("cpu").contiguous()
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{tuple(data.shape)}|{data.dtype}".encode())
    h.update(data.view(torch.uint8).numpy().tobytes() if data.numel() else b"")
    return "img:" + h.hexdigest()


def prefill(model, owner, embeds, ids, need, position_ids=None):
    """Prefill the whole prompt `embeds`, reusing a cached prefix of `ids`. Returns (loaded cache model, hidden state
    of the prompt's last segment, capacity)."""
    stats.clear()
    device, dtype = embeds.device, embeds.dtype
    entry, kvm, n = _take(model, owner, ids, need, device, dtype)
    stats.update(prompt_len=len(ids), prefix_len=n)
    start, x = n, None
    try:
        for pos in _checkpoint_positions(ids, n) + [len(ids)]:
            # a segment after a prefix continues the DeltaNet state in one batched forward (the attention mask is
            # rectangular), unlike a resumed wired state, which feeds its tokens through the decode kernels
            x, _, _ = model.model.forward(None, embeds=embeds[:, start:pos], attention_mask=None, past_key_values=kvm.caches,
                                          position_ids=None if position_ids is None else position_ids[..., start:pos])
            entry.checkpoints[pos] = _snapshot(model, kvm, device)
            start = pos
    except BaseException:
        _keep(entry, ids)
        raise
    entry.ids = list(ids)
    _current.update(entry=entry, kvm=kvm, device=device, model=model)
    return kvm, x, entry.capacity


def finish(ids, generated):
    """Checkpoint the prompt plus the generated tokens the DeltaNet state has committed, keep the entry, and forget
    others past the budget."""
    entry, kvm, device, model = (_current.get(k) for k in ("entry", "kvm", "device", "model"))
    _current.clear()
    stats["gen_tokens"] = len(generated)
    full = list(ids) + list(generated)
    lin = next(iter(_linear(kvm).values()))
    # deferred commit: a decode step leaves the DeltaNet state untouched until the next step, so the state lags the
    # index by the last step's still-uncommitted tokens
    idx = lin.index - lin.uncommitted
    if len(ids) < idx <= len(full):
        try:
            entry.checkpoints[idx] = _snapshot(model, kvm, device)
            entry.ids = full[:idx]
        except Exception as error:  # the generation succeeded: resume the next turn from the prompt's end instead
            logging.warning("llm state cache: could not checkpoint the reply: %s", error)
    _keep(entry, entry.ids)
    stats["entries"] = len(_entries)
    stats["cpu_gb"] = round(sum(e.nbytes() for e in _entries) / 1e9, 3)
    logging.info("LLM_PREFIX_CACHE %s", json.dumps(stats))


def _keep(entry, ids):
    """Put an entry back as the most recently used, holding ids up to its last checkpoint inside them; drop entries it
    makes redundant and forget others past the budget."""
    n = max((p for p in entry.checkpoints if p <= len(ids)), default=0)
    if entry.state.patcher is not None and entry.state.patcher.is_dynamic():
        entry.state.patcher.set_in_use_by_current_prompt(False)
    if n == 0:
        entry.state.release()
        return
    entry.ids = list(ids[:n])
    keep = sorted(p for p in entry.checkpoints if p <= n)
    entry.checkpoints = {p: entry.checkpoints[p] for p in keep[:1] + keep[1:][-CKPT_RECENT:]}
    _tick[0] += 1
    entry.used = _tick[0]
    for e in [e for e in _entries if e.model() is entry.model() and e.key == entry.key and e.ids == entry.ids[:len(e.ids)]]:
        _drop(e)  # a re-queued prompt: the new entry holds everything the old one did
    _entries.append(entry)
    _enforce_budget(entry)


def abort():
    """A generate failed after prefill: keep the conversation up to the end of its prompt (decode only wrote past it)."""
    entry = _current.get("entry")
    _current.clear()
    if entry is not None:
        _keep(entry, entry.ids)
