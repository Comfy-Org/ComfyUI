"""Prompt state cache on dynamic VRAM: greedy output with the cache equals a fresh generate across a chat, a history
edit, two interleaved conversations and the KV model moved out of VRAM and RAM between turns. Run on a disposable CUDA
host."""
import os
from pathlib import Path
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import comfy_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
import comfy_aimdo.model_vbar  # noqa: E402 -- binds the library aimdo.init loaded
import comfy.ldm.wan.model_animate2  # noqa: F401 -- initialize the model registry before the patcher
from comfy import memory_management, model_management as mm, model_patcher, model_prefetch, model_state, ops
from comfy.text_encoders import llm_state_cache as cache, qwen35 as qwen
import folder_paths  # noqa: E402,F401 -- imported at startup in ComfyUI; without it this script crashes at exit

memory_management.aimdo_enabled = True
device = torch.device("cuda", 0)
qwen.QWEN35_MODELS["probe"] = dict(vision=dict(hidden_size=32, num_heads=2, intermediate_size=64, depth=1))
END = list(cache.MSG_END)


class Probe(qwen.Qwen35):
    model_type = "probe"


config = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
              layer_types=qwen._qwen35_layer_types(4), num_attention_heads=2, num_key_value_heads=1,
              head_dim=256, linear_num_key_heads=2, linear_num_value_heads=2,
              linear_key_head_dim=128, linear_value_head_dim=128, mtp=True, lm_head=True, stop_tokens=[])


def message(seed, n=12):
    return [10 + (seed * 7 + k) % 80 for k in range(n)] + END


table = {}
hidden = {}


def embed(ids):
    # in-vocab tokens use the model's own embedding, as decode does for the tokens it feeds back
    for t in ids:
        if t not in table:
            table[t] = model.model.embed_tokens.weight[t].float().cpu() if t < config["vocab_size"] else \
                torch.randn(64, generator=torch.Generator().manual_seed(len(table) + 1))
    return torch.stack([table[t] for t in ids]).unsqueeze(0).to(device, torch.bfloat16)


def generate(model, owner, ids, cached):
    state = model_state.ModelState()
    state.owner = owner
    mm.register_ephemeral_model(state)
    logits, first = model.logits, []
    model.logits = lambda x: first.append(x[:, -1].float().cpu()) or logits(x)
    try:
        with cache.call_mode("on" if cached else "off"):
            out = model.generate(embed(ids), do_sample=False, max_length=16, mtp=True, model_state=state,
                                 prefix_cache=list(ids) if cached else None)
    finally:
        del model.logits
    key = tuple(ids)
    end_node()
    # the prompt's last position after prefill, against the plain run of the same prompt: greedy ids alone can hide a
    # wrong state
    if not cached:
        hidden[key] = first[0]
    elif key in hidden:
        torch.testing.assert_close(first[0], hidden[key], rtol=0.05, atol=0.05)  # bf16
    return out, dict(cache.stats)


def end_node():
    # what the executor does after every node
    model_prefetch.cleanup_prefetch_queues()
    mm.reset_cast_buffers()
    comfy_aimdo.model_vbar.vbars_reset_watermark_limits()
    mm.cleanup_ephemeral_models()


def managed(owner):
    return owner.get_attachment("model_state_model")[1]


def move_out(owner, ram):
    """What loading another model does: free all VRAM (and, under RAM pressure, the KV model's RAM)."""
    patcher = managed(owner)
    mm.free_memory(1e30, device)
    assert patcher.loaded_size() == 0
    if ram:
        patcher.partially_unload_ram(1e32)
        assert patcher.loaded_ram_size() == 0


with torch.inference_mode():
    cache.MODE = "on"
    torch.manual_seed(37)
    memory_management.aimdo_enabled = False
    model = Probe(config, torch.bfloat16, "cpu", ops.manual_cast)
    memory_management.aimdo_enabled = True
    for name, p in model.named_parameters():
        p.copy_(torch.randn_like(p) * (0.05 if "norm" in name else 0.08))
    model.model.lm_head.weight[:8].mul_(4)
    owner = model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"))
    mm.load_models_gpu([owner])
    owner.set_in_use_by_current_prompt(True)

    for graphs in (False, True):
        mm.args.disable_cuda_graphs = not graphs
        for entry in list(cache._entries):
            cache._drop(entry)
        system = message(0, 40)
        a, b = system + message(1), system + message(2)
        moves = [None, "vram", None, "ram"]
        previous = previous_b = 0
        for turn in range(4):
            plain, _ = generate(model, owner, a, False)
            if moves[turn]:
                generate(model, owner, a, True)  # the entry is resident again; move it out before the cached turn
                move_out(owner, moves[turn] == "ram")
            out, stats = generate(model, owner, a, True)
            assert out == plain, (graphs, turn, out, plain)
            assert turn == 0 or previous < stats["prefix_len"] < len(a), stats  # inside the previous reply
            # interleave a second conversation sharing the system message
            plain_b, _ = generate(model, owner, b, False)
            out_b, stats_b = generate(model, owner, b, True)
            assert out_b == plain_b, (graphs, turn, "b")
            assert stats_b["prefix_len"] == len(system) if turn == 0 else previous_b < stats_b["prefix_len"] < len(b), stats_b
            print("LLM_CACHE_CUDA_PASS", graphs, turn, moves[turn], stats["prefix_len"], stats_b["prefix_len"], flush=True)  # noqa: T201
            previous, previous_b = len(a), len(b)
            a = a + out + END + message(10 + turn)
            b = b + out_b + END + message(20 + turn)
        # back to back, nothing in between: each turn resumes the entry still resident in the managed KV model
        turns, expected = [a], []
        for turn in range(2):
            expected.append(generate(model, owner, turns[-1], False)[0])
            turns.append(turns[-1] + expected[-1] + END + message(40 + turn))
        generate(model, owner, b, True)  # b is the last loaded entry; a's first cached turn reloads it
        read, reads = model_state._read_tensors, []
        model_state._read_tensors = lambda patcher: reads.append(1) or read(patcher)
        for turn in range(2):
            reads.clear()
            out, stats = generate(model, owner, turns[turn], True)
            assert out == expected[turn] and stats["prefix_len"] > len(system), (graphs, "back to back", turn, stats)
        model_state._read_tensors = read
        assert not reads  # resident: the second turn never copied the KV out to the CPU
        a = turns[1]
        # editing the latest message cuts the conversation back to the checkpoint before it (older checkpoints are pruned)
        cut = len(a) - len(message(30))
        edited = a[:cut] + message(30)
        plain, _ = generate(model, owner, edited, False)
        out, stats = generate(model, owner, edited, True)
        assert out == plain and len(system) < stats["prefix_len"] <= cut and not stats.get("fork"), stats
        # past the entry limit the oldest conversation is forgotten; it comes back from the kept one's system message
        cache.MAX_ENTRIES = 1
        generate(model, owner, edited + message(31), True)  # keeps only this conversation
        assert len(cache._entries) == 1
        plain, _ = generate(model, owner, b, False)
        out, stats = generate(model, owner, b, True)
        assert out == plain and stats["prefix_len"] == len(system) and stats.get("fork"), stats  # from the kept one
        cache.MAX_ENTRIES = 4
        print("LLM_CACHE_CUDA_EDIT_EVICT_PASS", graphs, flush=True)  # noqa: T201
    for entry in list(cache._entries):
        cache._drop(entry)
    mm.unload_model_and_clones(owner)
print("LLM_CACHE_CUDA_ALL_PASS", flush=True)  # noqa: T201
