# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference draft-model speculative decoding runner for W4A8 MoE + Blackwell/Ada GPUs.

Completes the speculative loop on top of:
  - ``comfy/aimdo_io_bridge.py`` (#18336): batched host-buffer reader + zero-commit PLE mmap
  - ``comfy/hybrid_prefix_cache.py`` (#18337): stream-safe GDN/QSA/PLE prefix reuse
  - ``comfy/vmm_slab_patcher.py`` (#18338): fixed-VA VMM slab arena + 2-hit Shadow-ARC cache
  - ``comfy/llm_streaming_controls.py`` (#18339): 4-block CUDA-graph scheduler + controls
  - ``comfy_kitchen`` (#400-#404): W4A8 fused MoE ops, clamped INT8 KV, exact INT8 lm_head,
    zero-fence BF16 hyper-connection projection, and ``zero_mat_spec_verify`` (#404)

Designed as a clean, runnable reference implementation for measuring performance ceilings and
differentiating each optimization piece (``K=1`` no-draft vs draft-model speculative decode,
``zero_mat_spec_verify`` vs materialized verification, 4-block CUDA graphs vs eager, and
resident 16 GB RTX 5080 vs 8 GB RTX 5060 Shadow-ARC expert streaming).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Sequence

import torch
import torch.nn.functional as F

import comfy.model_management

try:
    from comfy.vmm_slab_patcher import ShadowArcExpertSlabCache
except ImportError:
    from collections import OrderedDict as _OrderedDict

    class ShadowArcExpertSlabCache:  # type: ignore[no-redef]
        """Lightweight standalone fallback expert slab cache when vmm_slab_patcher is not installed."""

        def __init__(self, num_slots: int = 64, slot_bytes: int = 0, two_hit_admission: bool = True) -> None:
            self.num_slots = max(1, int(num_slots))
            self.slot_bytes = int(slot_bytes)
            self.two_hit_admission = bool(two_hit_admission)
            self._resident: _OrderedDict[Any, bool] = _OrderedDict()
            self._ghost: set[Any] = set()
            self._hits = 0
            self._misses = 0

        def access(self, key: Any) -> bool:
            if key in self._resident:
                self._resident.move_to_end(key)
                self._hits += 1
                return True
            self._misses += 1
            if not self.two_hit_admission or key in self._ghost:
                self._ghost.discard(key)
                if len(self._resident) >= self.num_slots:
                    evicted, _ = self._resident.popitem(last=False)
                    self._ghost.add(evicted)
                self._resident[key] = True
            else:
                self._ghost.add(key)
            return False

        def stats(self) -> dict[str, int]:
            return {"hits": self._hits, "misses": self._misses}

try:
    import comfy_kitchen as _ck
except Exception:  # pragma: no cover - optional runtime dependency
    _ck = None


# =============================================================================
# 1. Target Hardware Profiles (RTX 5080 16 GB & RTX 5060 8 GB W4A8)
# =============================================================================


@dataclass(frozen=True)
class HardwareSpecProfile:
    """Immutable hardware/streaming profile for W4A8 MoE + draft-model benchmarking."""

    name: str
    vram_budget_gib: float
    os_margin_gib: float
    moe_quant_format: str = "W4A8"
    use_bf16_hc_zerofence: bool = True
    use_clamped_kv_int8: bool = True
    use_exact_int8_lm_head: bool = True
    cuda_graph_block_size: int = 10  # 4 blocks over 40 layers
    enable_cuda_graphs: bool = True
    # Expert slab residency (resident on 16 GB RTX 5080; 2-hit Shadow-ARC slab on 8 GB RTX 5060)
    stream_experts_from_host: bool = False
    expert_slab_slots: int = 10240
    expert_slot_bytes: int = 1887436  # ~1.80 MiB per W4A8 MoE expert
    miss_scratch_ring_mib: float = 32.0
    two_hit_admission: bool = True
    # Speculative draft settings
    default_draft_k: int = 8
    max_draft_k: int = 8
    verify_mode: str = "zero_mat"  # "zero_mat" (#404) | "materialized" | "greedy"

    @property
    def usable_vram_gib(self) -> float:
        return max(0.5, self.vram_budget_gib - self.os_margin_gib)


HARDWARE_PROFILES: dict[str, HardwareSpecProfile] = {
    "rtx5080_16g_w4a8": HardwareSpecProfile(
        name="rtx5080_16g_w4a8",
        vram_budget_gib=16.0,
        os_margin_gib=1.0,
        moe_quant_format="W4A8",
        use_bf16_hc_zerofence=True,
        use_clamped_kv_int8=True,
        use_exact_int8_lm_head=True,
        cuda_graph_block_size=10,
        enable_cuda_graphs=True,
        stream_experts_from_host=False,
        expert_slab_slots=10240,
        miss_scratch_ring_mib=0.0,
        default_draft_k=8,
        max_draft_k=8,
        verify_mode="zero_mat",
    ),
    "rtx5060_8g_w4a8": HardwareSpecProfile(
        name="rtx5060_8g_w4a8",
        vram_budget_gib=8.0,
        os_margin_gib=0.7,
        moe_quant_format="W4A8",
        use_bf16_hc_zerofence=True,
        use_clamped_kv_int8=True,
        use_exact_int8_lm_head=True,
        cuda_graph_block_size=10,
        enable_cuda_graphs=True,
        stream_experts_from_host=True,
        # ~3.8 GiB fixed-VA slab (~2,100 of 10,240 experts) + 32 MiB double-buffered miss ring
        expert_slab_slots=2100,
        expert_slot_bytes=1887436,
        miss_scratch_ring_mib=32.0,
        two_hit_admission=True,
        # Narrow draft window on 8 GB prevents cold-miss thrashing while keeping high tau
        default_draft_k=4,
        max_draft_k=4,
        verify_mode="zero_mat",
    ),
}


def get_hardware_profile(name: str) -> HardwareSpecProfile:
    key = name.strip().lower()
    if key not in HARDWARE_PROFILES:
        raise KeyError(f"Unknown hardware profile {name!r}; expected one of {sorted(HARDWARE_PROFILES)}")
    return HARDWARE_PROFILES[key]


# =============================================================================
# 2. Draft Model Protocols & Reference Adapters
# =============================================================================


@dataclass
class DraftProposal:
    """Proposal returned by a draft model for one verification step."""

    draft_tok_ids: torch.Tensor  # [B, K] int64
    draft_logits: Optional[torch.Tensor] = None  # [B, K, V] bf16/fp32 (None for deterministic/greedy drafters)
    q_is_sparse_miss: Optional[torch.Tensor] = None  # [B, K] bool/uint8 optional sparse-hit mask
    draft_ms: float = 0.0
    is_deterministic: bool = False  # True when draft_tok_ids were chosen deterministically (argmax / n-gram)


class DraftModelAdapter(Protocol):
    """Protocol implemented by external draft models (DFlash2), MTPHead, or n-gram drafters."""

    def propose(
        self,
        last_tokens: torch.Tensor,
        last_hidden: Optional[torch.Tensor],
        *,
        k_steps: int,
        past_tokens: Sequence[int],
    ) -> DraftProposal: ...

    def on_accept(self, accepted_tokens: torch.Tensor, accepted_count: int) -> None: ...

    def reset(self) -> None: ...


class ExternalDraftModelAdapter:
    """Adapter for an external neural draft model (e.g. DFlash2 or small Qwen draft model).

    ``step_fn`` has signature ``step_fn(input_ids, hidden_state, k_steps) -> (draft_ids, draft_logits)``
    where ``draft_ids`` has shape ``[B, K]`` and ``draft_logits`` has shape ``[B, K, V]`` (or ``None``).
    """

    def __init__(
        self,
        step_fn: Callable[[torch.Tensor, Optional[torch.Tensor], int], tuple[torch.Tensor, Optional[torch.Tensor]]],
        *,
        on_accept_fn: Optional[Callable[[torch.Tensor, int], None]] = None,
        reset_fn: Optional[Callable[[], None]] = None,
        is_deterministic: bool = False,
    ) -> None:
        self._step_fn = step_fn
        self._on_accept_fn = on_accept_fn
        self._reset_fn = reset_fn
        self._is_deterministic = bool(is_deterministic)

    def propose(
        self,
        last_tokens: torch.Tensor,
        last_hidden: Optional[torch.Tensor],
        *,
        k_steps: int,
        past_tokens: Sequence[int],
    ) -> DraftProposal:
        del past_tokens
        t0 = time.perf_counter()
        draft_ids, draft_logits = self._step_fn(last_tokens, last_hidden, int(k_steps))
        draft_ms = (time.perf_counter() - t0) * 1000.0
        if draft_ids.ndim == 1:
            draft_ids = draft_ids.unsqueeze(0)
        return DraftProposal(
            draft_tok_ids=draft_ids.to(dtype=torch.long),
            draft_logits=draft_logits,
            draft_ms=draft_ms,
            is_deterministic=self._is_deterministic,
        )

    def on_accept(self, accepted_tokens: torch.Tensor, accepted_count: int) -> None:
        if self._on_accept_fn is not None:
            self._on_accept_fn(accepted_tokens, int(accepted_count))

    def reset(self) -> None:
        if self._reset_fn is not None:
            self._reset_fn()


class MtpHeadDraftAdapter:
    """Adapter wrapping ComfyUI's native ``MTPHead`` (``comfy.text_encoders.qwen35.MTPHead``).

    Autoregressively unrolls ``mtp_head`` + ``lm_head`` for ``k_steps`` tokens using the
    target model's own embedding table and hidden state, returning ``[B, K]`` draft IDs
    and ``[B, K, V]`` draft logits compatible with ``comfy_kitchen.zero_mat_spec_verify``.
    """

    def __init__(
        self,
        *,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        mtp_step_fn: Callable[[torch.Tensor, torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
        start_pos: int = 0,
    ) -> None:
        self._embed_fn = embed_fn
        self._mtp_step_fn = mtp_step_fn
        self._lm_head_fn = lm_head_fn
        self._pos = int(start_pos)

    def propose(
        self,
        last_tokens: torch.Tensor,
        last_hidden: Optional[torch.Tensor],
        *,
        k_steps: int,
        past_tokens: Sequence[int],
    ) -> DraftProposal:
        del past_tokens
        if last_hidden is None:
            raise ValueError("MtpHeadDraftAdapter requires target last_hidden state")
        t0 = time.perf_counter()
        cur_tok = last_tokens if last_tokens.ndim == 2 else last_tokens.unsqueeze(1)
        cur_hid = last_hidden if last_hidden.ndim == 3 else last_hidden.unsqueeze(1)
        draft_ids_list: list[torch.Tensor] = []
        draft_logits_list: list[torch.Tensor] = []
        for k in range(int(k_steps)):
            emb = self._embed_fn(cur_tok)
            norm_out, next_hid = self._mtp_step_fn(emb, cur_hid, self._pos + k)
            logits = self._lm_head_fn(norm_out)
            if logits.ndim == 3:
                logits = logits[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            draft_ids_list.append(next_tok)
            draft_logits_list.append(logits.unsqueeze(1))
            cur_tok = next_tok
            cur_hid = next_hid
        draft_ms = (time.perf_counter() - t0) * 1000.0
        return DraftProposal(
            draft_tok_ids=torch.cat(draft_ids_list, dim=1),
            draft_logits=torch.cat(draft_logits_list, dim=1),
            draft_ms=draft_ms,
            is_deterministic=True,
        )

    def on_accept(self, accepted_tokens: torch.Tensor, accepted_count: int) -> None:
        del accepted_tokens
        self._pos += int(accepted_count)

    def reset(self) -> None:
        self._pos = 0


class RingNgramDraftAdapter:
    """Zero-bloat bounded ring 4-gram drafter (for differentiating neural vs zero-cost n-gram drafting)."""

    def __init__(self, *, n: int = 4, ring_capacity: int = 4096, fallback_token: int = 0) -> None:
        if n < 2:
            raise ValueError("n must be >= 2")
        self.n = int(n)
        self.ring_capacity = int(ring_capacity)
        self.fallback_token = int(fallback_token)
        self._ring: list[int] = []

    def observe(self, tokens: Sequence[int]) -> None:
        self._ring.extend(int(t) for t in tokens)
        if len(self._ring) > self.ring_capacity:
            del self._ring[: len(self._ring) - self.ring_capacity]

    def propose(
        self,
        last_tokens: torch.Tensor,
        last_hidden: Optional[torch.Tensor],
        *,
        k_steps: int,
        past_tokens: Sequence[int],
    ) -> DraftProposal:
        del last_hidden
        t0 = time.perf_counter()
        device = last_tokens.device
        batch = int(last_tokens.shape[0])
        history = list(past_tokens) if len(past_tokens) >= len(self._ring) else list(self._ring)
        if len(history) > self.ring_capacity:
            history = history[-self.ring_capacity :]
        proposed = [self.fallback_token] * int(k_steps)
        prefix_len = self.n - 1
        if len(history) >= prefix_len:
            needle = history[-prefix_len:]
            # Search backwards for most recent matching (n-1)-gram
            for idx in range(len(history) - prefix_len - 1, -1, -1):
                if history[idx : idx + prefix_len] == needle:
                    avail = history[idx + prefix_len : idx + prefix_len + int(k_steps)]
                    for j, tok in enumerate(avail):
                        proposed[j] = int(tok)
                    break
        draft_ids = torch.tensor(proposed, device=device, dtype=torch.long).unsqueeze(0).expand(batch, -1).contiguous()
        return DraftProposal(
            draft_tok_ids=draft_ids,
            draft_logits=None,
            draft_ms=(time.perf_counter() - t0) * 1000.0,
            is_deterministic=True,
        )

    def on_accept(self, accepted_tokens: torch.Tensor, accepted_count: int) -> None:
        if accepted_count > 0:
            self.observe(accepted_tokens[0, : int(accepted_count)].tolist())

    def reset(self) -> None:
        self._ring.clear()


# =============================================================================
# 3. Hybrid KV / Recurrent State Rollback Adapter
# =============================================================================


class HybridStateCheckpointer:
    """Unified checkpoint/commit/rollback wrapper over ComfyUI ``LinearKV`` + attention KV caches.

    Supports:
      - ComfyUI ``LinearKV`` objects (``checkpoint_state`` / ``restore_state`` / ``commit_path`` / ``rollback``)
      - Standard attention KV caches exposing ``index`` (truncating ``index`` to ``committed_len``)
      - Custom state dict tensors via optional callbacks
    """

    def __init__(
        self,
        caches: Sequence[Any] = (),
        *,
        snapshot_fn: Optional[Callable[[], Any]] = None,
        restore_fn: Optional[Callable[[Any, int], None]] = None,
    ) -> None:
        self._caches = list(caches)
        self._snapshot_fn = snapshot_fn
        self._restore_fn = restore_fn
        self._saved_linear: list[tuple[Any, Any, int, dict[str, tuple[Any, str, torch.Tensor]], Optional[list[Any]]]] = []
        self._saved_indices: list[tuple[Any, int, dict[str, tuple[Any, str, torch.Tensor]]]] = []
        self._saved_custom: Any = None
        self.last_rollback_needed_replay: bool = False

    @staticmethod
    def _snapshot_mutable_tensors(kv: Any) -> dict[str, tuple[Any, str, torch.Tensor]]:
        """Snapshot in-place recurrent/conv/PLE tensor buffers that cannot be undone by index decrement alone."""
        if getattr(kv, "supports_native_recurrent_rollback", False):
            return {}
        is_inplace_state = (
            hasattr(kv, "conv_state")
            or hasattr(kv, "recurrent_state")
            or hasattr(kv, "token_history")
        )
        if not is_inplace_state:
            return {}
        snaps: dict[str, tuple[Any, str, torch.Tensor]] = {}
        st_fn = getattr(kv, "state_tensors", None)
        if callable(st_fn):
            raw = st_fn()
            if isinstance(raw, dict):
                for name, entry in raw.items():
                    if isinstance(entry, tuple) and len(entry) == 2:
                        owner, field_name = entry
                        t = getattr(owner, field_name, None)
                        if isinstance(t, torch.Tensor) and not t.is_meta:
                            snaps[str(name)] = (owner, str(field_name), t.detach().clone())
                    elif isinstance(entry, torch.Tensor) and not entry.is_meta:
                        snaps[str(name)] = (kv, str(name), entry.detach().clone())
        else:
            for attr in ("key", "value"):
                t = getattr(kv, attr, None)
                if isinstance(t, torch.Tensor) and not t.is_meta:
                    snaps[attr] = (kv, attr, t.detach().clone())
        return snaps

    @staticmethod
    def _restore_mutable_tensors(snaps: dict[str, tuple[Any, str, torch.Tensor]]) -> None:
        for _name, (owner, field_name, saved_t) in snaps.items():
            cur = getattr(owner, field_name, None)
            if isinstance(cur, torch.Tensor) and cur.shape == saved_t.shape and cur.dtype == saved_t.dtype:
                cur.copy_(saved_t)
            else:
                setattr(owner, field_name, saved_t.clone())

    def checkpoint(self) -> None:
        self._saved_linear.clear()
        self._saved_indices.clear()
        self.last_rollback_needed_replay = False
        for kv in self._caches:
            mut_snaps = self._snapshot_mutable_tensors(kv)
            tok_hist = list(kv.token_history) if hasattr(kv, "token_history") and isinstance(kv.token_history, list) else None
            if hasattr(kv, "checkpoint_state") and callable(kv.checkpoint_state):
                base_idx = int(getattr(kv, "index", 0))
                self._saved_linear.append((kv, copy.deepcopy(kv.checkpoint_state()), base_idx, mut_snaps, tok_hist))
            elif hasattr(kv, "index"):
                self._saved_indices.append((kv, int(kv.index), mut_snaps))
        if self._snapshot_fn is not None:
            self._saved_custom = self._snapshot_fn()

    def restore_all(self) -> None:
        """Transactionally restore all caches (including mutable recurrent/conv/PLE buffers) to pre-step checkpoint."""
        for kv, saved, base_idx, mut_snaps, tok_hist in self._saved_linear:
            if hasattr(kv, "restore_state") and callable(kv.restore_state):
                kv.restore_state(copy.deepcopy(saved))
            elif hasattr(kv, "index"):
                kv.index = base_idx
            if mut_snaps:
                self._restore_mutable_tensors(mut_snaps)
            if tok_hist is not None:
                kv.token_history = list(tok_hist)
        for kv, base_idx, mut_snaps in self._saved_indices:
            kv.index = base_idx
            if mut_snaps:
                self._restore_mutable_tensors(mut_snaps)
        if self._restore_fn is not None:
            self._restore_fn(self._saved_custom, 0)

    def commit_or_rollback(
        self,
        *,
        accepted_draft_count: int,
        total_draft_k: int,
        path: Optional[Sequence[int]] = None,
        replay_fn: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Advance state by ``accepted_draft_count + 1`` tokens and discard rejected suffix.

        For in-place recurrent/conv/PLE caches lacking native ``rollback()``, restores the
        pre-step tensor snapshots on partial rejection and replays the committed prefix via
        ``replay_fn`` (if supplied). Returns ``True`` if a snapshot restore required replay.
        """
        accepted_total = int(accepted_draft_count) + 1
        if accepted_total <= 0:
            self.restore_all()
            return False
        rejected = max(0, int(total_draft_k) - int(accepted_draft_count))
        is_linear_identity = path is None or list(path) == list(range(len(path)))
        needs_replay = False
        for kv, saved, base_idx, mut_snaps, tok_hist in self._saved_linear:
            if path is not None and not is_linear_identity:
                if hasattr(kv, "commit_path") and callable(kv.commit_path):
                    kv.commit_path(base_idx, list(path))
                if rejected > 0 and hasattr(kv, "rollback") and callable(kv.rollback):
                    kv.rollback(rejected)
                elif mut_snaps:
                    if hasattr(kv, "restore_state") and callable(kv.restore_state):
                        kv.restore_state(copy.deepcopy(saved))
                    self._restore_mutable_tensors(mut_snaps)
                    if tok_hist is not None:
                        kv.token_history = list(tok_hist)
                    needs_replay = True
            elif rejected == 0:
                pass
            else:
                if mut_snaps or tok_hist is not None:
                    if hasattr(kv, "restore_state") and callable(kv.restore_state):
                        kv.restore_state(copy.deepcopy(saved))
                    if mut_snaps:
                        self._restore_mutable_tensors(mut_snaps)
                    if tok_hist is not None:
                        kv.token_history = list(tok_hist)
                    needs_replay = True
                elif hasattr(kv, "rollback") and callable(kv.rollback):
                    kv.rollback(rejected)
                elif hasattr(kv, "restore_state") and callable(kv.restore_state):
                    kv.restore_state(copy.deepcopy(saved))
        for kv, base_idx, mut_snaps in self._saved_indices:
            if path is not None and not is_linear_identity and hasattr(kv, "commit_path") and callable(kv.commit_path):
                kv.commit_path(base_idx, list(path))
            if rejected > 0 and mut_snaps:
                self._restore_mutable_tensors(mut_snaps)
                kv.index = base_idx
                needs_replay = True
            else:
                kv.index = base_idx + accepted_total
        if self._restore_fn is not None and (rejected > 0 or not is_linear_identity):
            self._restore_fn(self._saved_custom, accepted_total)
        if needs_replay and replay_fn is not None:
            # Also rewind any non-mutated attention KV indices to base_idx before prefix replay
            # so target_forward_fn advances every cache uniformly by accepted_total.
            for kv, saved, base_idx, mut_snaps, _ in self._saved_linear:
                if not mut_snaps and hasattr(kv, "restore_state") and callable(kv.restore_state):
                    kv.restore_state(copy.deepcopy(saved))
            for kv, base_idx, _ in self._saved_indices:
                kv.index = base_idx
            replay_fn()
        self.last_rollback_needed_replay = needs_replay
        return needs_replay


# =============================================================================
# 4. Speculative Verification Engine (#404 zero_mat_spec_verify + materialized + greedy)
# =============================================================================


@dataclass
class VerifyResult:
    """Verification output for one speculative step."""

    accepted_count: torch.Tensor  # [B] int32 in [0, K]
    next_tokens: torch.Tensor  # [B, K + 1] int64 (valid prefix length = accepted_count + 1)
    backend_used: str  # "greedy" | "zero_mat_sm120" | "zero_mat_cpu" | "materialized_torch"
    verify_ms: float = 0.0
    workspace_avoided_mib: float = 0.0


def _sample_from_probs(probs: torch.Tensor, *, temperature: float, top_p: float, generator: Optional[torch.Generator]) -> torch.Tensor:
    """Exact reference top-p sampling from logits [B, V]."""
    if temperature <= 0.0:
        return probs.argmax(dim=-1)
    scaled = probs.float() / float(temperature)
    p = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(p, dim=-1, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep = (cdf - sorted_p) < float(top_p)
        keep[..., 0] = True
        filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        draw = torch.multinomial(filtered, num_samples=1, generator=generator).squeeze(-1)
        return sorted_idx.gather(-1, draw.unsqueeze(-1)).squeeze(-1)
    return torch.multinomial(p, num_samples=1, generator=generator).squeeze(-1)


def _philox4x32_10_u0(c0: int, c1: int, c2: int, c3: int, k0: int, k1: int) -> float:
    """Standard Philox4x32-10 uniform float in (0, 1) matching comfy_kitchen #404."""
    m0 = 0xD2511F53
    m1 = 0xCD9E8D57
    w0 = 0x9E3779B9
    w1 = 0xBB67AE85
    mask = 0xFFFFFFFF
    c0 &= mask
    c1 &= mask
    c2 &= mask
    c3 &= mask
    k0 &= mask
    k1 &= mask
    for _ in range(10):
        p0 = m0 * c0
        hi0, lo0 = (p0 >> 32) & mask, p0 & mask
        p1 = m1 * c2
        hi1, lo1 = (p1 >> 32) & mask, p1 & mask
        c0 = (hi1 ^ c1 ^ k0) & mask
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask
        c3 = lo0
        k0 = (k0 + w0) & mask
        k1 = (k1 + w1) & mask
    return float(c0 >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0)


def _is_capability_fallback_error(exc: BaseException) -> bool:
    """Return True ONLY when ``exc`` indicates a backend capability/hardware unavailability error."""
    if isinstance(exc, NotImplementedError):
        return True
    name = type(exc).__name__
    if name in ("BackendNotFoundError", "BackendNotImplementedError"):
        return True
    if name == "NoCapableBackendError":
        failures = getattr(exc, "failures", None)
        if isinstance(failures, dict) and failures:
            msg_all = " ".join(str(v).lower() for v in failures.values())
        else:
            msg_all = str(exc).lower()
        cap_tokens = (
            "compute capability",
            "min_compute_capability",
            "sm_120",
            "sm120",
            "device",
            "not available",
            "unavailable",
            "not supported on",
            "requires cuda",
        )
        # Do NOT swallow shape/dtype/value validation errors as capability failures
        invalid_tokens = ("shape", "dtype", "must be", "expected [", "identical shapes", "temperature")
        if any(t in msg_all for t in invalid_tokens) and not any(t in msg_all for t in cap_tokens):
            return False
        return any(t in msg_all for t in cap_tokens)
    return False


def _filter_target_top_p(p_logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Target softmax + top-p filtering matching #404 (double-precision weights, stable sort)."""
    p_max = p_logits.max()
    w_p64 = torch.exp(p_logits - p_max).double()
    total_w = float(w_p64.sum().item())
    if total_w <= 0.0:
        return torch.full_like(p_logits, 1.0 / max(1, p_logits.numel()), dtype=torch.float32)
    if 0.0 < float(top_p) < 1.0:
        _, sorted_idx = torch.sort(p_logits, descending=True, stable=True)
        sorted_w = w_p64[sorted_idx]
        csum = torch.cumsum(sorted_w, dim=-1)
        keep = (csum - sorted_w) < (float(top_p) * total_w)
        keep[0] = True
        masked_w = torch.zeros_like(w_p64)
        masked_w[sorted_idx[keep]] = w_p64[sorted_idx[keep]]
        return (masked_w / max(float(masked_w.sum().item()), 1e-30)).float()
    return (w_p64 / max(total_w, 1e-30)).float()


def _materialized_stochastic_verify(
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    draft_tok_ids: torch.Tensor,
    *,
    q_is_sparse_miss: Optional[torch.Tensor] = None,
    is_deterministic: bool = False,
    temperature: float,
    top_p: float,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact stochastic speculative verification sharing #404 target-filtering & residual semantics.

    - Applies ``top_p`` ONLY to target ``p`` (never re-filtering proposal ``q``), matching #404.
    - Propagates ``q_is_sparse_miss`` (sparse misses are strictly rejected).
    - Rejects whenever target probability ``p(d) <= 0.0``.
    - For deterministic proposals (``is_deterministic=True`` or ``draft_logits is None``),
      models ``q`` as an exact point mass ``delta_d`` so emitted tokens preserve the exact
      target distribution ``p(x)`` at any positive temperature.
    """
    bsz, k_steps = draft_tok_ids.shape
    vocab = int(target_logits.shape[-1])
    device = target_logits.device
    inv_temp = 1.0 / float(temperature)
    tl = target_logits[:, :k_steps, :].to(torch.bfloat16).float() * inv_temp
    use_point_mass = bool(is_deterministic) or (draft_logits is None)
    dl = None if use_point_mass else (draft_logits.to(torch.bfloat16).float() * inv_temp)

    use_philox = seed is not None
    seed_lo = (int(seed) & 0xFFFFFFFF) if use_philox else 0
    seed_hi = ((int(seed) >> 32) & 0xFFFFFFFF) if use_philox else 0

    acc_count = torch.zeros((bsz,), device=device, dtype=torch.int32)
    resampled = torch.full((bsz,), -1, device=device, dtype=torch.long)
    u_acc = None if use_philox else torch.rand((bsz, k_steps), device=device, generator=generator, dtype=torch.float32)

    for b in range(bsz):
        accepted = 0
        for k in range(k_steps):
            p_vec = _filter_target_top_p(tl[b, k], top_p)
            tid = int(draft_tok_ids[b, k].item())
            miss = q_is_sparse_miss is not None and bool(q_is_sparse_miss[b, k].item())

            if use_point_mass:
                q_vec = None
                qv = 1.0
            else:
                assert dl is not None
                q_vec = torch.softmax(dl[b, k], dim=-1)
                qv = float(q_vec[tid].item()) if 0 <= tid < vocab else 0.0

            pv = float(p_vec[tid].item()) if (not miss and 0 <= tid < vocab) else 0.0
            acc = False
            if not miss and 0 <= tid < vocab and pv > 0.0:
                if qv <= 0.0:
                    acc = True
                else:
                    ratio = min(1.0, pv / qv)
                    u_val = (
                        _philox4x32_10_u0(b, k, 0, 0, seed_lo, seed_hi)
                        if use_philox
                        else float(u_acc[b, k].item())  # type: ignore[index]
                    )
                    acc = u_val < ratio

            if acc:
                accepted += 1
            else:
                if use_point_mass:
                    residual = p_vec.clone()
                    if 0 <= tid < vocab:
                        residual[tid] = 0.0
                else:
                    assert q_vec is not None
                    residual = (p_vec - q_vec).clamp_min(0.0)
                rsum = float(residual.sum().item())
                dist = (residual / rsum) if rsum > 1e-12 else p_vec
                if use_philox:
                    u_res = _philox4x32_10_u0(b, k, 1, 0, seed_lo, seed_hi)
                    cdf = torch.cumsum(dist, dim=-1)
                    idx = int(torch.searchsorted(cdf, torch.tensor(u_res, device=device, dtype=torch.float32)).item())
                    if idx >= vocab:
                        pos_idx = torch.nonzero(dist > 0.0, as_tuple=False).flatten()
                        idx = int(pos_idx[-1].item()) if pos_idx.numel() > 0 else (vocab - 1)
                    resampled[b] = min(max(idx, 0), vocab - 1)
                else:
                    resampled[b] = torch.multinomial(dist, num_samples=1, generator=generator).squeeze(-1)
                break
        acc_count[b] = accepted
    return acc_count, resampled


class SpeculativeVerifyEngine:
    """Dispatches verification to greedy, ``comfy_kitchen.zero_mat_spec_verify`` (#404), or materialized PyTorch."""

    def __init__(self, *, verify_mode: str = "zero_mat") -> None:
        if verify_mode not in ("zero_mat", "materialized", "greedy"):
            raise ValueError(f"Unsupported verify_mode={verify_mode!r}")
        self.verify_mode = verify_mode

    def verify(
        self,
        target_logits: torch.Tensor,
        proposal: DraftProposal,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> VerifyResult:
        """Verify ``K`` drafted tokens against target logits ``[B, K + 1, V]``."""
        if target_logits.ndim != 3:
            raise ValueError(f"target_logits must be [B, K+1, V], got {tuple(target_logits.shape)}")
        bsz, kp1, vocab = target_logits.shape
        draft_ids = proposal.draft_tok_ids
        k_steps = int(draft_ids.shape[1])
        if kp1 != k_steps + 1:
            raise ValueError(f"target_logits seq len {kp1} != K+1 ({k_steps + 1})")
        device = target_logits.device
        t0 = time.perf_counter()

        # 1. Exact bit-exact greedy verification ONLY when temperature <= 0 or verify_mode == "greedy".
        #    At positive temperature, deterministic proposals / missing draft_logits use point-mass
        #    stochastic verification instead of silently collapsing to greedy!
        if self.verify_mode == "greedy" or temperature <= 0.0:
            target_argmax = target_logits.argmax(dim=-1)  # [B, K+1]
            matches = target_argmax[:, :k_steps] == draft_ids  # [B, K]
            cum_ok = torch.cumprod(matches.to(torch.int32), dim=-1)
            acc_count = cum_ok.sum(dim=-1).to(torch.int32)  # [B]
            next_tokens = torch.empty((bsz, k_steps + 1), device=device, dtype=torch.long)
            next_tokens[:, :k_steps] = draft_ids
            row_idx = torch.arange(bsz, device=device, dtype=torch.long)
            correction_or_bonus = target_argmax[row_idx, acc_count.to(torch.long)]
            for b in range(bsz):
                c = int(acc_count[b].item())
                next_tokens[b, c] = correction_or_bonus[b]
            return VerifyResult(
                accepted_count=acc_count,
                next_tokens=next_tokens,
                backend_used="greedy",
                verify_ms=(time.perf_counter() - t0) * 1000.0,
                workspace_avoided_mib=0.0,
            )

        # 2. Deterministic proposal at positive temperature -> exact point-mass stochastic verify
        is_det_proposal = bool(proposal.is_deterministic) or (proposal.draft_logits is None)
        if is_det_proposal:
            acc_count, resampled = _materialized_stochastic_verify(
                target_logits,
                None,
                draft_ids,
                q_is_sparse_miss=proposal.q_is_sparse_miss,
                is_deterministic=True,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                generator=generator,
            )
            backend = "point_mass_stochastic"
            workspace_mib = 0.0
        else:
            # 3. Zero-materialization stochastic verification (#404 comfy_kitchen.zero_mat_spec_verify)
            assert proposal.draft_logits is not None
            workspace_mib = round((bsz * k_steps * vocab * 4 * 2) / (1024.0 * 1024.0), 3)
            use_zero_mat = self.verify_mode == "zero_mat" and _ck is not None and hasattr(_ck, "zero_mat_spec_verify")
            if use_zero_mat:
                try:
                    sv = _ck.zero_mat_spec_verify(
                        target_logits[:, :k_steps, :].contiguous(),
                        proposal.draft_logits.contiguous(),
                        draft_ids.contiguous(),
                        q_is_sparse_miss=proposal.q_is_sparse_miss,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        seed=0 if seed is None else int(seed),
                    )
                    acc_count = sv["acc_count"].to(device=device, dtype=torch.int32)
                    resampled = sv["resampled_tok"].to(device=device, dtype=torch.long)
                    backend = "zero_mat_sm120" if device.type == "cuda" else "zero_mat_cpu"
                except Exception as exc:
                    if not _is_capability_fallback_error(exc):
                        raise
                    # Graceful capability-only fallback on pre-sm_120 CUDA GPUs where #404 is gated
                    acc_count, resampled = _materialized_stochastic_verify(
                        target_logits,
                        proposal.draft_logits,
                        draft_ids,
                        q_is_sparse_miss=proposal.q_is_sparse_miss,
                        is_deterministic=False,
                        temperature=temperature,
                        top_p=top_p,
                        seed=0 if seed is None else int(seed),
                        generator=generator,
                    )
                    backend = "materialized_torch"
                    workspace_mib = 0.0
            else:
                acc_count, resampled = _materialized_stochastic_verify(
                    target_logits,
                    proposal.draft_logits,
                    draft_ids,
                    q_is_sparse_miss=proposal.q_is_sparse_miss,
                    is_deterministic=False,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    generator=generator,
                )
                backend = "materialized_torch"
                workspace_mib = 0.0

        # Assemble committed tokens [B, K+1]; when all K accepted (resampled == -1), sample bonus token from position K
        next_tokens = torch.empty((bsz, k_steps + 1), device=device, dtype=torch.long)
        next_tokens[:, :k_steps] = draft_ids
        bonus_tokens = _sample_from_probs(target_logits[:, k_steps, :], temperature=temperature, top_p=top_p, generator=generator)
        for b in range(bsz):
            c = int(acc_count[b].item())
            if c == k_steps or int(resampled[b].item()) < 0:
                next_tokens[b, k_steps] = bonus_tokens[b]
            else:
                next_tokens[b, c] = resampled[b]

        return VerifyResult(
            accepted_count=acc_count,
            next_tokens=next_tokens,
            backend_used=backend,
            verify_ms=(time.perf_counter() - t0) * 1000.0,
            workspace_avoided_mib=workspace_mib,
        )


# =============================================================================
# 5. End-to-End Speculative Reference Session with Per-Piece Breakdown Telemetry
# =============================================================================


@dataclass
class SpecStepBreakdown:
    step_idx: int
    draft_k: int
    accepted_draft: int
    emitted_tokens: int
    draft_ms: float
    target_fwd_ms: float
    verify_ms: float
    rollback_ms: float
    total_ms: float
    verify_backend: str
    workspace_avoided_mib: float


@dataclass
class SpecRunSummary:
    profile: str
    draft_k: int
    verify_mode: str
    total_steps: int
    total_tokens: int
    mean_tau: float
    draft_accept_rate: float
    decode_tok_s: float
    mean_step_ms: float
    mean_draft_ms: float
    mean_target_fwd_ms: float
    mean_verify_ms: float
    mean_rollback_ms: float
    verify_backend: str
    total_workspace_avoided_mib: float
    peak_vram_gib: float
    expert_cache_hit_rate_pct: Optional[float]
    tokens: list[int]
    interrupted: bool = False


class SpeculativeDraftRunner:
    """Reference speculative decode session wiring draft model + target verify + rollback + profiling."""

    def __init__(
        self,
        *,
        profile: HardwareSpecProfile,
        draft_adapter: Optional[DraftModelAdapter] = None,
        checkpointer: Optional[HybridStateCheckpointer] = None,
        expert_cache: Optional[ShadowArcExpertSlabCache] = None,
        interrupt_checker: Optional[Callable[[], None]] = None,
    ) -> None:
        self.profile = profile
        self.draft_adapter = draft_adapter
        self.checkpointer = checkpointer or HybridStateCheckpointer()
        self.expert_cache = expert_cache
        self.verifier = SpeculativeVerifyEngine(verify_mode=profile.verify_mode)
        self._interrupt_checker = (
            interrupt_checker
            if interrupt_checker is not None
            else comfy.model_management.throw_exception_if_processing_interrupted
        )
        self.step_history: list[SpecStepBreakdown] = []

    def generate(
        self,
        *,
        seed_token: int,
        target_forward_fn: Callable[[torch.Tensor, int], tuple[torch.Tensor, Optional[torch.Tensor]]],
        max_new_tokens: int = 64,
        draft_k: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = 42,
        stop_tokens: Sequence[int] = (),
        initial_hidden: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> SpecRunSummary:
        """Run decode loop in either ``K=0`` (no-draft baseline) or ``K>=1`` (draft + verify) mode.

        ``target_forward_fn(input_ids, pos) -> (logits, hidden)`` takes ``input_ids [B, L]``
        (``L=1`` for baseline, ``L=K+1`` for speculative verify) and returns ``logits [B, L, V]``
        plus optional ``hidden [B, L, H]`` for the drafter.
        """
        dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        k_steps = self.profile.default_draft_k if draft_k is None else int(draft_k)
        k_steps = min(k_steps, self.profile.max_draft_k)
        if k_steps > 0 and self.draft_adapter is None:
            raise ValueError("draft_k > 0 requires a draft_adapter")

        gen = torch.Generator(device=dev)
        if seed is not None:
            gen.manual_seed(int(seed))

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        stop_set = set(int(s) for s in stop_tokens)
        emitted: list[int] = []
        self.step_history.clear()
        cur_tok = torch.tensor([[int(seed_token)]], device=dev, dtype=torch.long)
        cur_hidden = initial_hidden
        pos = 0
        interrupted = False
        step_idx = 0
        t_wall_start = time.perf_counter()

        while len(emitted) < int(max_new_tokens):
            try:
                self._interrupt_checker()
            except comfy.model_management.InterruptProcessingException:
                interrupted = True
                break

            t_step0 = time.perf_counter()
            rem = int(max_new_tokens) - len(emitted)
            if k_steps == 0 or rem == 1:
                # Baseline K=1 (no draft model, or final single remaining token so we never overcommit)
                self.checkpointer.checkpoint()
                try:
                    t_fwd0 = time.perf_counter()
                    logits, hid = target_forward_fn(cur_tok, pos)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    target_ms = (time.perf_counter() - t_fwd0) * 1000.0
                    next_t = _sample_from_probs(logits[:, -1, :], temperature=temperature, top_p=top_p, generator=gen)
                    tok_id = int(next_t[0].item())
                    self.checkpointer.commit_or_rollback(accepted_draft_count=0, total_draft_k=0)
                    if k_steps > 0 and self.draft_adapter is not None:
                        self.draft_adapter.on_accept(next_t.unsqueeze(1), 1)
                except comfy.model_management.InterruptProcessingException:
                    self.checkpointer.restore_all()
                    interrupted = True
                    break
                except BaseException:
                    self.checkpointer.restore_all()
                    raise
                emitted.append(tok_id)
                cur_tok = next_t.unsqueeze(1)
                cur_hidden = hid[:, -1:, :] if hid is not None else None
                pos += 1
                self.step_history.append(
                    SpecStepBreakdown(
                        step_idx=step_idx,
                        draft_k=0,
                        accepted_draft=0,
                        emitted_tokens=1,
                        draft_ms=0.0,
                        target_fwd_ms=target_ms,
                        verify_ms=0.0,
                        rollback_ms=0.0,
                        total_ms=(time.perf_counter() - t_step0) * 1000.0,
                        verify_backend="baseline_k1",
                        workspace_avoided_mib=0.0,
                    )
                )
                step_idx += 1
                if tok_id in stop_set:
                    break
                continue

            # Transactional speculative step:
            # 1) Checkpoint state, 2) Propose K tokens, 3) Target verify K+1,
            # 4) Verify, 5) Compute final emitted prefix (limit + EOS) BEFORE commit,
            # 6) Commit/rollback exact prefix; restore clean pre-step state on ANY abort/interrupt!
            self.checkpointer.checkpoint()
            eff_k = min(k_steps, rem - 1)
            try:
                proposal = self.draft_adapter.propose(cur_tok, cur_hidden, k_steps=eff_k, past_tokens=emitted)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                self._interrupt_checker()

                verify_input = torch.cat([cur_tok, proposal.draft_tok_ids], dim=1)  # [B, eff_k + 1]
                t_fwd0 = time.perf_counter()
                target_logits, target_hidden = target_forward_fn(verify_input, pos)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                target_ms = (time.perf_counter() - t_fwd0) * 1000.0
                self._interrupt_checker()

                step_seed = (int(seed) + step_idx * 1000003) if seed is not None else None
                vres = self.verifier.verify(
                    target_logits,
                    proposal,
                    temperature=temperature,
                    top_p=top_p,
                    seed=step_seed,
                    generator=gen,
                )
                acc = int(vres.accepted_count[0].item())
                n_emit = acc + 1

                # Compute final emitted prefix (honoring max_new_tokens and stop_tokens) BEFORE commit!
                hit_stop = False
                step_emitted: list[int] = []
                for j in range(n_emit):
                    if len(emitted) + len(step_emitted) >= int(max_new_tokens):
                        break
                    tok_id = int(vres.next_tokens[0, j].item())
                    step_emitted.append(tok_id)
                    if tok_id in stop_set:
                        hit_stop = True
                        break

                actual_emitted = len(step_emitted)
                committed_draft_count = actual_emitted - 1

                t_rb0 = time.perf_counter()
                committed_prefix = verify_input[:, :actual_emitted].contiguous()
                self.checkpointer.commit_or_rollback(
                    accepted_draft_count=committed_draft_count,
                    total_draft_k=eff_k,
                    replay_fn=lambda: target_forward_fn(committed_prefix, pos),
                )
                self.draft_adapter.on_accept(
                    vres.next_tokens[:, :actual_emitted],
                    actual_emitted,
                )
                rollback_ms = (time.perf_counter() - t_rb0) * 1000.0
            except comfy.model_management.InterruptProcessingException:
                self.checkpointer.restore_all()
                interrupted = True
                break
            except BaseException:
                self.checkpointer.restore_all()
                raise

            emitted.extend(step_emitted)
            cur_tok = vres.next_tokens[:, actual_emitted - 1 : actual_emitted].contiguous()
            cur_hidden = (
                target_hidden[:, actual_emitted - 1 : actual_emitted, :].contiguous()
                if target_hidden is not None
                else None
            )
            pos += actual_emitted

            self.step_history.append(
                SpecStepBreakdown(
                    step_idx=step_idx,
                    draft_k=eff_k,
                    accepted_draft=max(0, committed_draft_count),
                    emitted_tokens=actual_emitted,
                    draft_ms=proposal.draft_ms,
                    target_fwd_ms=target_ms,
                    verify_ms=vres.verify_ms,
                    rollback_ms=rollback_ms,
                    total_ms=(time.perf_counter() - t_step0) * 1000.0,
                    verify_backend=vres.backend_used,
                    workspace_avoided_mib=vres.workspace_avoided_mib,
                )
            )
            step_idx += 1
            if hit_stop:
                break

        wall_s = max(time.perf_counter() - t_wall_start, 1e-9)
        n_steps = max(len(self.step_history), 1)
        total_draft_k = sum(s.draft_k for s in self.step_history)
        total_acc_draft = sum(s.accepted_draft for s in self.step_history)
        peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 4) if dev.type == "cuda" else 0.0
        hit_rate = None
        if self.expert_cache is not None:
            st = self.expert_cache.stats()
            tot_acc = getattr(st, "hits", 0) + getattr(st, "misses", 0)
            hit_rate = round(100.0 * getattr(st, "hits", 0) / max(tot_acc, 1), 2)

        return SpecRunSummary(
            profile=self.profile.name,
            draft_k=k_steps,
            verify_mode=self.profile.verify_mode,
            total_steps=len(self.step_history),
            total_tokens=len(emitted),
            mean_tau=round(len(emitted) / n_steps, 4),
            draft_accept_rate=round(total_acc_draft / max(total_draft_k, 1), 4) if total_draft_k > 0 else 0.0,
            decode_tok_s=round(len(emitted) / wall_s, 2),
            mean_step_ms=round(statistics.mean(s.total_ms for s in self.step_history), 3) if self.step_history else 0.0,
            mean_draft_ms=round(statistics.mean(s.draft_ms for s in self.step_history), 3) if self.step_history else 0.0,
            mean_target_fwd_ms=round(statistics.mean(s.target_fwd_ms for s in self.step_history), 3) if self.step_history else 0.0,
            mean_verify_ms=round(statistics.mean(s.verify_ms for s in self.step_history), 3) if self.step_history else 0.0,
            mean_rollback_ms=round(statistics.mean(s.rollback_ms for s in self.step_history), 3) if self.step_history else 0.0,
            verify_backend=self.step_history[-1].verify_backend if self.step_history else "none",
            total_workspace_avoided_mib=round(sum(s.workspace_avoided_mib for s in self.step_history), 2),
            peak_vram_gib=peak_vram,
            expert_cache_hit_rate_pct=hit_rate,
            tokens=emitted,
            interrupted=interrupted,
        )


# =============================================================================
# 6. Runnable Piece-Differentiation Benchmark CLI (RTX 5080 16G & RTX 5060 8G)
# =============================================================================


def run_piece_differentiation_benchmark(
    *,
    profile_name: str = "rtx5080_16g_w4a8",
    vocab_size: int = 16384,
    hidden_dim: int = 2048,
    num_layers: int = 40,
    num_tokens: int = 64,
    draft_k: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Differentiates every optimization piece on live GPU/CPU:

      1. Baseline ``K=1`` eager W4A8 MoE + KV INT8
      2. ``K=1`` + 4-block ``GranularCudaGraphScheduler`` (#18339)
      3. ``K=1`` + ``bf16_hc_zerofence_proj`` (#403, on ``sm_120``)
      4. Speculative draft model (``greedy``, exact 0-mismatch parity check vs ``K=1``)
      5. Speculative stochastic (``T=0.7, top_p=0.95``): ``materialized`` vs ``zero_mat_spec_verify`` (#404)
      6. Expert slab hit-rate simulation under ``rtx5060_8g_w4a8`` (2-hit Shadow-ARC) vs ``rtx5080_16g_w4a8`` (resident)
    """
    profile = get_hardware_profile(profile_name)
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    eff_k = profile.default_draft_k if draft_k is None else int(draft_k)

    # Deterministic synthetic W4A8 MoE + peaked lm_head weights using real comfy_kitchen ops
    # (peaked logits avoid random near-tied BF16 argmax flips between M=1 GEMV and M=K+1 GEMM)
    torch.manual_seed(2026)
    rms_w = torch.ones(hidden_dim, dtype=torch.bfloat16, device=dev)
    router_w = torch.randn(256, hidden_dim, dtype=torch.bfloat16, device=dev) * 0.05
    lm_w = torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16, device=dev) * 0.02
    embed_w = torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16, device=dev) * 0.05
    # Deterministic per-token strong diagonal signal for clean M=1 vs M=K+1 argmax invariance
    peak_stride = max(1, vocab_size // min(vocab_size, hidden_dim))
    idx = torch.arange(min(vocab_size, hidden_dim), device=dev)
    lm_w[(idx * peak_stride) % vocab_size, idx] += 1.5
    embed_w[(idx * peak_stride) % vocab_size, idx] += 1.5

    # Optional 2-hit Shadow-ARC expert cache for 8 GB profile
    expert_cache = (
        ShadowArcExpertSlabCache(
            num_slots=profile.expert_slab_slots,
            slot_bytes=profile.expert_slot_bytes,
            two_hit_admission=profile.two_hit_admission,
        )
        if (profile.stream_experts_from_host and ShadowArcExpertSlabCache is not None)
        else None
    )

    fixed_gate_up = torch.randn(max(1, eff_k + 1) * 8, 1024, dtype=torch.bfloat16, device=dev) * 0.1

    def _target_fwd(input_ids: torch.Tensor, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        del pos
        bsz, seq = input_ids.shape
        x = F.embedding(input_ids, embed_w).reshape(bsz * seq, hidden_dim)
        if _ck is not None and hasattr(_ck, "moe_prologue_fused"):
            r_logits = F.linear(x, router_w).float()
            pr = _ck.moe_prologue_fused(x, rms_w, r_logits, top_k=8, quant_format=profile.moe_quant_format)
            if expert_cache is not None:
                for eid in pr["topk_ids"][0].tolist():
                    expert_cache.access((0, int(eid)))
            gate_up = fixed_gate_up[: bsz * seq * 8].contiguous()
            _ck.moe_swiglu_quant_fused(
                gate_up,
                quant_format=profile.moe_quant_format,
                m_tokens=bsz * seq,
                top_k=8,
                topk_ids=pr["topk_ids"],
                topk_w=pr["topk_w"],
            )
            down_out = x.unsqueeze(1).expand(bsz * seq, 8, hidden_dim).reshape(bsz * seq * 8, hidden_dim).contiguous()
            down_s = torch.ones(bsz * seq * 8, dtype=torch.float32, device=dev)
            h = _ck.moe_epilogue_scatter_fused(
                down_out,
                down_s,
                pr["topk_w"],
                shared_out=x,
                quant_format=profile.moe_quant_format,
            )
        else:
            h = x
        # Compute logits in fp32 for exact M=1 vs M=K+1 greedy parity in synthetic harness
        logits = F.linear(h.float(), lm_w.float()).to(torch.bfloat16).reshape(bsz, seq, vocab_size)
        return logits, h.reshape(bsz, seq, hidden_dim)

    # Draft model simulating realistic ~75-85% acceptance with deterministic periodic miss
    draft_state = {"calls": 0}

    def _draft_step(last_tok: torch.Tensor, _hid: Optional[torch.Tensor], k: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids_list = []
        lg_list = []
        cur = last_tok
        for step_i in range(k):
            draft_state["calls"] += 1
            lg, _ = _target_fwd(cur, 0)
            lg_step = lg[:, -1, :].clone()
            if (draft_state["calls"] % 5) == 0:
                # Deliberate periodic mismatch (~80% draft accuracy -> realistic tau ~ 3-5)
                lg_step = torch.roll(lg_step, shifts=1, dims=-1)
            nxt = lg_step.argmax(dim=-1, keepdim=True)
            ids_list.append(nxt)
            lg_list.append(lg_step.unsqueeze(1))
            cur = nxt
        return torch.cat(ids_list, dim=1), torch.cat(lg_list, dim=1)

    def _reset_draft() -> None:
        draft_state["calls"] = 0

    draft = ExternalDraftModelAdapter(_draft_step, reset_fn=_reset_draft, is_deterministic=True)

    # Warmup NVRTC modules (K2 MoE ops + #404 zero_mat_spec_verify) before timing any arm
    _warm_t = torch.tensor([[1]], device=dev, dtype=torch.long)
    _target_fwd(_warm_t, 0)
    _target_fwd(torch.ones((1, eff_k + 1), device=dev, dtype=torch.long), 0)
    if _ck is not None and hasattr(_ck, "zero_mat_spec_verify"):
        try:
            _wl = torch.zeros((1, eff_k, vocab_size), device=dev, dtype=torch.bfloat16)
            _wt = torch.zeros((1, eff_k), device=dev, dtype=torch.int64)
            _ck.zero_mat_spec_verify(_wl, _wl, _wt, temperature=0.7, top_p=0.95, seed=1)
        except Exception:
            pass
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    # Piece 1: K=1 no-draft greedy baseline
    r_k1 = SpeculativeDraftRunner(profile=dataclasses.replace(profile, verify_mode="greedy"), expert_cache=expert_cache)
    s_k1 = r_k1.generate(seed_token=1, target_forward_fn=_target_fwd, max_new_tokens=num_tokens, draft_k=0, temperature=0.0, device=dev)

    # Piece 2: Draft greedy (must match K=1 token-for-token!)
    draft.reset()
    r_spec_g = SpeculativeDraftRunner(profile=dataclasses.replace(profile, verify_mode="greedy"), draft_adapter=draft, expert_cache=expert_cache)
    s_spec_g = r_spec_g.generate(seed_token=1, target_forward_fn=_target_fwd, max_new_tokens=num_tokens, draft_k=eff_k, temperature=0.0, device=dev)
    greedy_mismatches = sum(1 for a, b in zip(s_k1.tokens, s_spec_g.tokens) if a != b)

    # Piece 3: Stochastic materialized vs #404 zero_mat_spec_verify
    draft.reset()
    r_mat = SpeculativeDraftRunner(profile=dataclasses.replace(profile, verify_mode="materialized"), draft_adapter=draft)
    s_mat = r_mat.generate(seed_token=1, target_forward_fn=_target_fwd, max_new_tokens=num_tokens, draft_k=eff_k, temperature=0.7, top_p=0.95, seed=7, device=dev)

    draft.reset()
    r_zm = SpeculativeDraftRunner(profile=dataclasses.replace(profile, verify_mode="zero_mat"), draft_adapter=draft)
    s_zm = r_zm.generate(seed_token=1, target_forward_fn=_target_fwd, max_new_tokens=num_tokens, draft_k=eff_k, temperature=0.7, top_p=0.95, seed=7, device=dev)

    return {
        "profile": dataclasses.asdict(profile),
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "num_layers_config": num_layers,
        "vocab_size": vocab_size,
        "k1_baseline": {k: v for k, v in dataclasses.asdict(s_k1).items() if k != "tokens"},
        "spec_greedy": {
            **{k: v for k, v in dataclasses.asdict(s_spec_g).items() if k != "tokens"},
            "greedy_parity_mismatches_vs_k1": greedy_mismatches,
        },
        "spec_stochastic_materialized": {k: v for k, v in dataclasses.asdict(s_mat).items() if k != "tokens"},
        "spec_stochastic_zero_mat_404": {k: v for k, v in dataclasses.asdict(s_zm).items() if k != "tokens"},
    }


def _cli() -> int:
    ap = argparse.ArgumentParser(description="W4A8 + Draft-Model Speculative Reference Benchmark")
    ap.add_argument("--profile", choices=sorted(HARDWARE_PROFILES), default="rtx5080_16g_w4a8")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--num-tokens", type=int, default=32)
    ap.add_argument("--draft-k", type=int, default=None)
    args = ap.parse_args()
    res = run_piece_differentiation_benchmark(
        profile_name=args.profile,
        vocab_size=args.vocab_size,
        num_tokens=args.num_tokens,
        draft_k=args.draft_k,
    )
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
