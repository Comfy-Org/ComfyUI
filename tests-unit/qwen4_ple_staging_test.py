"""CPU reference checks for batched PLE and speculative state ownership."""

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from comfy.cli_args import args

args.cpu = True

import comfy.model_patcher
import comfy.ops
from comfy.text_encoders import qwen4
from comfy.text_encoders.qwen4_ple_cache import HostPLEStagingCache


CPU = torch.device("cpu")
MULTIPLIERS = (-7046029254386353131, 31337, 65537)
OFFSETS = (0, 29, 60, 91)
VOCABS = (29, 31, 31, 37)


def _initialize(ple):
    emb = ple.ple_embedding
    emb.layer_multipliers.copy_(torch.tensor(MULTIPLIERS))
    emb.ngram_heads_offsets.copy_(torch.tensor(OFFSETS))
    emb.ngram_heads_vocab_sizes.copy_(torch.tensor(VOCABS))
    table = emb.ngram_embedding
    weights = torch.arange(128 * 8).view(128, 8).float() / 128 - 4
    if table.single_table:
        table.weight_table.weight.detach().copy_(weights)
        return weights
    for i, part in enumerate(weights.split(table.shard_sizes)):
        getattr(table, f"shard_{i}").weight.detach().copy_(part)
    table.weight_scale.detach().fill_(0.37)
    return weights.to(torch.float8_e4m3fn).float() * table.weight_scale.item()


def _make_ple(shards=(128,), **kwargs):
    config = qwen4.Qwen4Config(
        hidden_size=16, hc_count=2, ple_n_heads=4, ple_head_dim=8, ple_eos_token_id=2,
        ple_shard_sizes=list(shards), ple_fp8=len(shards) > 1, **kwargs,
    )
    ple = qwen4.Qwen4PLE(config, device=CPU, dtype=torch.float32, ops=comfy.ops.manual_cast)
    return ple, _initialize(ple)


def _sequential(weights, sequences, histories, dtype):
    # Scalar oracle with EOS truncation and unsigned 64-bit wraparound.
    result, updated = [], []
    for tokens, history in zip(sequences, histories):
        rows = []
        for token in tokens:
            previous = (2, 2, *history)
            recent = previous[-1]
            older = 2 if recent == 2 else previous[-2]
            mask = (1 << 64) - 1
            pair = ((token * MULTIPLIERS[0]) ^ (recent * MULTIPLIERS[1])) & mask
            triple = pair ^ ((older * MULTIPLIERS[2]) & mask)
            for head, value in enumerate((pair, pair, triple, triple)):
                rows.append(weights[OFFSETS[head] + value % VOCABS[head]])
            history = [*history, token][-2:]
        updated.append(history)
        result.append(torch.stack(rows).reshape(len(tokens), -1))
    return torch.stack(result).to(dtype), updated[0] if len(updated) == 1 else updated


def _state(history):
    return qwen4.PLEState(None, None, 3, None, None, token_history=history)


@pytest.mark.parametrize("length", range(1, 17))
@pytest.mark.parametrize("shards", [(128,), (19, 64, 45)])
def test_independent_windows(length, shards):
    ple, weights = _make_ple(shards)
    for batch in range(1, 17):
        histories = [[i, i + 1] for i in range(batch)]
        sequences = [[-1, i, 2, 999999, 7, 7, 7, 7, -(1 << 63), (1 << 63) - 1, 2, i, 7, 1, 2, 3][:length]
                     for i in range(batch)]
        state = _state(histories[0] if batch == 1 else histories)
        before = state.checkpoint_state()
        expected, history = _sequential(weights, sequences, histories, torch.bfloat16)
        actual = ple.prepare_host_embedding(torch.tensor(sequences), state, target_device=CPU)
        assert torch.equal(actual, expected)
        assert state.token_history == history
        state.restore_state(before)
        ple.prefetch_tokens(sequences, state)
        assert state.checkpoint_state() == before
        out = torch.empty_like(expected)
        got = ple.prepare_host_embedding(None, state, host_token_ids=sequences, target_device=CPU, out=out)
        assert got.data_ptr() == out.data_ptr()
        assert torch.equal(got, expected)
        assert state.token_history == history
    ple.ple_embedding.ngram_embedding.staging.close()


def test_mapped_hot_rows_eviction_and_budget(tmp_path, monkeypatch):
    ple, weights = _make_ple()
    table = ple.ple_embedding.ngram_embedding
    mapped = torch.from_file(str(tmp_path / "rows.bin"), shared=True, size=weights.numel()).view_as(weights)
    mapped.copy_(weights)
    table.weight_table.weight = torch.nn.Parameter(mapped)
    cache = table.staging = HostPLEStagingCache(8, max_bytes=640, capacity=3)
    reads = []
    read = table._read_rows

    def counted(rows, dtype):
        reads.append(rows)
        return read(rows, dtype)

    monkeypatch.setattr(table, "_read_rows", counted)

    def gather(ids, dtype=torch.float32):
        result = table.host_rows_from_cpu_indices(np.array(ids), target_device=CPU, out_dtype=dtype)
        assert torch.equal(result, weights[ids].to(dtype))
        assert cache.allocated_bytes <= cache.max_bytes
        return result

    saved = gather([0, 3, 1, 3])
    ptr = cache._staging.data_ptr()
    gather([3, 0, 3])
    assert reads == [[0, 3, 1]]
    assert (cache.hits, cache.misses) == (4, 3)
    gather([5, 3, 0])
    assert cache.evictions == 1
    gather([1, 3])
    assert reads[-2:] == [[5], [1]]
    assert cache._staging.data_ptr() == ptr
    assert torch.equal(saved, weights[[0, 3, 1, 3]])
    gather([4, 5, 6, 7, 8, 3, 4, 5])
    gather([8, 3, 4, 5], torch.bfloat16)
    gather(list(range(100)))
    assert table.weight_table.weight.data_ptr() == mapped.data_ptr()
    table._invalidate_shard_cache()
    assert cache.allocated_bytes == 0


def test_inference_handoff_reload_and_oversize_prompt():
    ple, weights = _make_ple(ple_cache_bytes=1024)
    table = ple.ple_embedding.ngram_embedding
    cache = table.staging
    tokens = [3, 8, 9, 2]
    expected, _ = _sequential(weights, [tokens], [[]], torch.bfloat16)
    with torch.inference_mode():
        assert torch.equal(ple.prepare_host_embedding(None, host_token_ids=tokens, target_device=CPU), expected)
    ple.prefetch_tokens(tokens)
    assert torch.equal(ple.prepare_host_embedding(None, host_token_ids=tokens, target_device=CPU), expected)
    table.load_state_dict({"weight_table.weight": weights + 1})
    assert cache.allocated_bytes == 0
    expected, _ = _sequential(weights + 1, [tokens], [[]], torch.bfloat16)
    assert torch.equal(ple.prepare_host_embedding(None, host_token_ids=tokens, target_device=CPU), expected)
    full = torch.tensor([tokens * 4])
    ple.prefetch_tokens(full)
    ple.prepare_host_embedding(full, target_device=CPU)
    assert cache.allocated_bytes == 1024
    assert torch.equal(ple.prepare_host_embedding(None, host_token_ids=tokens, target_device=CPU), expected)
    assert len(cache._hot) > 0
    long_prompt = tokens * 64
    ple.prefetch_tokens(long_prompt)
    assert cache._pending is None
    actual = ple.prepare_host_embedding(None, host_token_ids=long_prompt, target_device=CPU)
    expected, _ = _sequential(weights + 1, [long_prompt], [[]], torch.bfloat16)
    assert torch.equal(actual, expected)
    assert cache.allocated_bytes <= 1024
    table.to("meta")
    assert table.weight_table.weight.device.type == "cpu" and cache.allocated_bytes == 0


def test_large_sharded_fp8_gather():
    table = qwen4.ShardedHostEmbedding([157, 64, 91], 128, fp8=True, ops=comfy.ops.manual_cast)
    table.weight_scale.detach().fill_(0.37)
    parts = []
    for i, size in enumerate(table.shard_sizes):
        part = torch.arange(size * 128).reshape(size, 128).remainder(201).to(torch.float8_e4m3fn)
        getattr(table, f"shard_{i}").weight.detach().copy_(part)
        parts.append(part.float())
    reference = (torch.cat(parts) * table.weight_scale.item()).bfloat16()
    ids = np.arange(256).reshape(16, 16)
    for indices in (ids, ids + 56, ids):
        got = table.host_rows_from_cpu_indices(indices, target_device=CPU, out_dtype=torch.bfloat16)
        assert torch.equal(got, reference[indices])
    table.to("meta")
    assert all(p.device.type == "cpu" for p in table.parameters())


def test_prefetch_fence_cancel_and_rollback(monkeypatch):
    ple, weights = _make_ple()
    emb = ple.ple_embedding
    cache = emb.ngram_embedding.staging
    ple.gpu_cache = qwen4.GPUPLECache(8, 128, 4, 8, CPU, torch.bfloat16)
    entered, resume = threading.Event(), threading.Event()
    original = emb._hash_window
    workers = []

    def blocked(*args):
        workers.append(threading.current_thread())
        entered.set()
        assert resume.wait(5)
        return original(*args)

    monkeypatch.setattr(emb, "_hash_window", blocked)
    state = _state([1, 9])
    tokens = [1, 2, 3, 4]
    ple.prefetch_tokens(tokens, state)
    assert entered.wait(5)
    assert workers[0].daemon and workers[0] is not threading.current_thread()
    tokens[0] = 77
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(ple.prepare_host_embedding, None, state, host_token_ids=[1, 2, 3, 4], target_device=CPU)
        assert not pending.done()
        resume.set()
        actual = pending.result(timeout=5)
    expected, _ = _sequential(weights, [[1, 2, 3, 4]], [[1, 9]], torch.bfloat16)
    assert torch.equal(actual, expected) and len(workers) == 1

    entered.clear()
    resume.clear()
    ple.prefetch_tokens(tokens, state)
    assert entered.wait(5)
    with ThreadPoolExecutor(1) as pool:
        cancelled = pool.submit(cache.cancel_prefetch)
        assert not cancelled.done()
        resume.set()
        cancelled.result(timeout=5)
    assert state.token_history == [3, 4]
    ple.prefetch_tokens(tokens, state)
    state.restore_state({"token_history": [9, 2], "index": 2})
    actual = ple.prepare_host_embedding(None, state, host_token_ids=tokens, target_device=CPU, update_history=False)
    expected, _ = _sequential(weights, [tokens], [[9, 2]], torch.bfloat16)
    assert torch.equal(actual, expected) and state.token_history == [9, 2]
    cache.close()
    assert not workers[0].is_alive() and cache.allocated_bytes == 0


def test_prefetch_error_and_concurrent_consumers(monkeypatch):
    ple, weights = _make_ple()
    table = ple.ple_embedding.ngram_embedding
    state = _state([5, 6])

    def fail(*args):
        raise OSError("read failed")

    with monkeypatch.context() as patch:
        patch.setattr(table, "_read_rows", fail)
        ple.prefetch_tokens([1], state)
        with pytest.raises(OSError, match="read failed"):
            ple.prepare_host_embedding(None, state, host_token_ids=[1], target_device=CPU)
        assert state.token_history == [5, 6]

    def run(i):
        tokens = [i, 2, 5, i]
        state = _state([i, i])
        ple.prefetch_tokens(tokens, state)
        got = ple.prepare_host_embedding(None, state, host_token_ids=tokens, target_device=CPU)
        expected, _ = _sequential(weights, [tokens], [[i, i]], torch.bfloat16)
        assert torch.equal(got, expected)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, range(32)))
    table.staging.close()


def _tiny_model():
    torch.manual_seed(110)
    cfg = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128, hc_count=4, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, mrope_section=[2, 1, 1], indexer_n_heads=0, indexer_head_dim=0, indexer_budget=0,
        indexer_compress_ratio=0, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
        linear_value_head_dim=16, ple_layer_idx=0, ple_n_heads=4, ple_head_dim=8, ple_shard_sizes=[128],
        ple_eos_token_id=2, mtp=True, stop_tokens=[],
    )
    model = qwen4.Qwen4(cfg, dtype=torch.float32, device=CPU, ops=comfy.ops.manual_cast)
    for name, parameter in model.named_parameters():
        if "A_log" in name:
            parameter.detach().uniform_(-2, -0.5)
        else:
            parameter.detach().normal_(0, 0.05)
    ple = model.model.layers[0].ple
    return model, ple, _initialize(ple)


def test_forward_mtp_and_invalidation(monkeypatch):
    model, ple, weights = _tiny_model()
    ids = torch.tensor([[5, 6, 2, 8, 9, 10]])
    cache = ple.ple_embedding.ngram_embedding.staging

    def sequential(token_ids, ple_state=None, *, host_token_ids=None, out_dtype, update_history=True, **kwargs):
        sequences = [host_token_ids] if host_token_ids is not None else token_ids.tolist()
        hist = ple_state.token_history if ple_state is not None and ple_state.index else []
        histories = [hist] if len(sequences) == 1 else hist or [[] for _ in sequences]
        result, updated = _sequential(weights, sequences, histories, out_dtype)
        if update_history and ple_state is not None:
            ple_state.token_history = updated
        return result

    def run():
        batch_kv = model.create_cache(batch_size=2, max_seq_len=32)
        batch_prompt, _ = model.forward_logits(torch.tensor([[3, 4, 5], [9, 2, 1]]), batch_kv)
        batch_step, _ = model.forward_logits(torch.tensor([[6], [2]]), batch_kv)
        assert batch_kv["ple_state"].token_history == [[5, 6], [1, 2]]
        kv = model.create_cache(max_seq_len=32)
        prompt, _ = model.forward_logits(ids, kv)
        step, _ = model.forward_logits(torch.tensor([[3]]), kv)
        state = kv["ple_state"]
        verify, _, _, commit = model.model._run_eager_verify_step([7, 6, 5, 4], kv["caches"], state, CPU, torch.float32)
        assert state.token_history == [10, 3]
        commit(2)
        assert state.token_history == [7, 6]
        tokens = model.generate(model.model.embed_tokens(ids), initial_input_ids=ids, max_length=12,
                                do_sample=False, temperature=0.0, execution_dtype=torch.float32, mtp="3")
        return tokens, [batch_prompt, batch_step, prompt, step, verify, state.conv_state.clone()]

    with monkeypatch.context() as patch:
        patch.setattr(ple, "prefetch_tokens", lambda *args, **kwargs: None)
        patch.setattr(ple, "prepare_host_embedding", sequential)
        expected, reference = run()
    counters = qwen4.attach_qwen4_execution_counters(model)
    actual, results = run()
    assert counters.mtp_steps > 0
    assert actual == expected and len(actual) == 12
    assert all(torch.equal(a, b) for a, b in zip(results, reference))
    assert cache.allocated_bytes == 0
    ple.prefetch_tokens([3, 2, 1])
    model.invalidate_cuda_graphs()
    assert cache.allocated_bytes == 0 and cache._shutdown is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned CUDA transfers")
def test_pinned_transfer_reuse_across_streams():
    ple, weights = _make_ple()
    table = ple.ple_embedding.ngram_embedding
    device = torch.device("cuda")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    results = []
    for i in range(32):
        tokens = [[i + j] * (1, 4, 8, 16)[i % 4] for j in range(16)]
        expected, _ = _sequential(weights, tokens, [[]] * 16, torch.bfloat16)
        with torch.cuda.stream(streams[i % 2]):
            ple.prefetch_tokens(tokens, pin=True)
            out = torch.empty_like(expected, device=device)
            actual = ple.prepare_host_embedding(None, host_token_ids=tokens, target_device=device, out=out)
            assert table.staging._staging.is_pinned()
            assert actual.data_ptr() == out.data_ptr()
            results.append((actual, expected))
    table.staging.close()
    assert table.weight_table.weight.device.type == "cpu"
    for actual, expected in results:
        assert torch.equal(actual.cpu(), expected)


def test_decode_prefetch_bypasses_device_cache(monkeypatch):
    ple, weights = _make_ple()
    ple.gpu_cache = qwen4.GPUPLECache(8, 128, 4, 8, CPU, torch.bfloat16)
    table = ple.ple_embedding.ngram_embedding
    read = table._read_rows
    workers = []

    def record(*args):
        workers.append(threading.current_thread())
        return read(*args)

    monkeypatch.setattr(table, "_read_rows", record)
    ple.prefetch_tokens([5])
    actual = ple.prepare_host_embedding(None, host_token_ids=[5], target_device=CPU)
    expected, _ = _sequential(weights, [[5]], [[]], torch.bfloat16)
    assert torch.equal(actual, expected)
    assert len(workers) == 1 and workers[0] is not threading.current_thread()
    assert not ple.gpu_cache.slots


def test_device_rows_match_host_with_repeated_tokens_and_eviction(monkeypatch):
    model, ple, weights = _tiny_model()
    calls = []
    table = ple.ple_embedding.ngram_embedding
    lookup = table.staging.lookup

    def record(key, prepare, *args, **kwargs):
        calls.append(prepare()[0])
        return lookup(key, prepare, *args, **kwargs)

    monkeypatch.setattr(table.staging, "lookup", record)
    ple.gpu_cache = qwen4.GPUPLECache(3, 128, 4, 8, CPU, torch.bfloat16)

    def check(tokens):
        expected, _ = _sequential(weights, [tokens], [[]], torch.bfloat16)
        actual = ple.prepare_host_embedding(torch.tensor(tokens), host_token_ids=tokens, target_device=CPU)
        assert torch.equal(actual, expected)

    check([5, 5])
    check([5, 5])
    check([6, 7])
    check([5, 5])
    check([5, 7])
    assert list(map(len, calls)) == [8, 8, 4, 4]
    check([5])
    assert list(map(len, calls)) == [8, 8, 4, 4, 4]
    assert ple.gpu_cache.vocab_to_slot[6] == -1
    patcher = comfy.model_patcher.ModelPatcher(model, CPU, CPU)
    for invalidate in (model.invalidate_vbar_cuda_graphs, model.invalidate_cuda_graphs, patcher.unpatch_model):
        if ple.gpu_cache is None:
            ple.gpu_cache = qwen4.GPUPLECache(1, 128, 4, 8, CPU, torch.bfloat16)
        rows = weakref.ref(ple.gpu_cache.gpu_ple_values)
        slots = weakref.ref(ple.gpu_cache.vocab_to_slot)
        invalidate()
        assert ple.gpu_cache is None and rows() is None and slots() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA allocator")
def test_ple_device_cache_release():
    model, ple, weights = _tiny_model()
    device = torch.device("cuda:0")
    tokens = [5, 7, 5, 2, 5, 7, 8, 9]
    ids = torch.tensor(tokens, device=device)
    expected, _ = _sequential(weights, [tokens], [[]], torch.bfloat16)
    baseline = torch.cuda.memory_allocated(device)
    for invalidate in (model.invalidate_vbar_cuda_graphs, model.invalidate_cuda_graphs):
        ple.gpu_cache = qwen4.GPUPLECache(16, 128, 4, 8, device, torch.bfloat16)
        for _ in range(2):
            actual = ple.prepare_host_embedding(ids, host_token_ids=tokens, target_device=device)
            assert torch.equal(actual.cpu(), expected)
            del actual
        invalidate()
        assert torch.cuda.memory_allocated(device) == baseline
