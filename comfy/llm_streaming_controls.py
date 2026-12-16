"""LLM streaming decode, immutable bridge controls, granular CUDA-graph scheduling, and pressure wiring.

Combines:
  - Frozen :class:`LlmBridgeControls` (8-bit ``lm_head`` default, finite-``fp16`` KV
    clamp with ``65280.0`` BF16 cap + ``nan_to_num``, ``W4A16``/``W4A8``/``W6A8`` MoE
    dispatch + prefill-only ``NVFP4 M>=64`` guard, and native ``BF16`` HC invariant).
  - :class:`GranularCudaGraphScheduler` for 4-block granular CUDA-graph capture plans.
  - :class:`LlmStreamingSession` for ComfyUI-native token streaming with mid-step
    :class:`comfy.model_management.InterruptProcessingException` unwind (``< 10 ms``,
    0 leaked KV slots, optional VMM release).
  - Non-invasive registration of :func:`comfy.hybrid_prefix_cache.prefix_caches_release_memory`
    into :func:`comfy.vmm_slab_patcher.vbars_free`.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch

import comfy.model_management

logger = logging.getLogger("comfy.llm_streaming_controls")

DEFAULT_TOKENIZER_PATHS: tuple[Path, ...] = ()
LLM_TOKENIZER_PATH_ENV: str = "COMFY_LLM_TOKENIZER_PATH"

ALLOWED_LM_HEAD_MODES: tuple[str, ...] = (
    "auto",
    "fp8_exact",
    "int8_exact",
    "bf16_full",
    "approx_top_p32",
)

ALLOWED_MOE_DECODE_PRECISIONS: tuple[str, ...] = (
    "w4a16",
    "w4a8",
    "w6a8",
    "fp8",
    "bf16",
)

K_KEEP_MAX = 64
CENTER_SEED_FALLBACK_FULL_VOCAB = "full_vocab_bf16"
VERIFY_ZERO_MAT_STOCHASTIC = "zero_mat_spec_verify"
VERIFY_GREEDY_EXACT = "greedy_exact_argmax"

FP16_FINITE_MAX: float = 65504.0
# Kitchen K2 group-64 INT8 KV scale ceiling: 515.5 * 127 = 65468.5 <= 65504.0
# (516.0 * 127 = 65532.0 overflows FP16 to inf).
FP16_GROUP64_MAX_SCALE: float = 515.5
# Largest bfloat16 finite value <= 65504.0 (65504.0 rounds UP to 65536.0 in bf16 -> inf in fp16).
BF16_FP16_SAFE_MAX: float = 65280.0
# Smallest positive subnormal fp16 scale floor to prevent underflow-to-zero on tiny non-zero groups.
FP16_MIN_POSITIVE_SCALE: float = 2.0 ** -24
NVFP4_MIN_TOKENS_M: int = 64
DEFAULT_CUDA_GRAPH_BLOCK_SIZE: int = 4

KV_FORMAT_FLOAT: str = "float"
KV_FORMAT_INT8_GROUP64_FP16: str = "int8_group64_fp16"
KV_FORMAT_INT8_BUTTERFLY_PER_TOKEN_FP32: str = "int8_butterfly_per_token_fp32"
ALLOWED_KV_FORMATS: tuple[str, ...] = (
    KV_FORMAT_FLOAT,
    KV_FORMAT_INT8_GROUP64_FP16,
    KV_FORMAT_INT8_BUTTERFLY_PER_TOKEN_FP32,
)

KV_CACHE_MODE_BF16: str = "bf16"
KV_CACHE_MODE_INT8_SINK5: str = "int8_sink5"
ALLOWED_KV_CACHE_MODES: tuple[str, ...] = (
    KV_CACHE_MODE_BF16,
    KV_CACHE_MODE_INT8_SINK5,
)
KV_INT8_SINK5_PREFIX_LEN: int = 5


def _validate_positive_float_not_bool(
    val: Any, name: str, *, max_val: Optional[float] = None
) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a numeric float (not bool), got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0 or (max_val is not None and f > max_val):
        bound = f"(0, {max_val}]" if max_val is not None else "> 0"
        raise ValueError(f"{name} must be finite in {bound}, got {val!r}")
    return f


def _validate_int_not_bool(val: Any, name: str, *, min_val: int = 0) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an int (not bool), got {val!r}")
    iv = int(val)
    if iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val!r}")
    return iv


# ---------------------------------------------------------------------------
# Cooperative vbars_free() -> prefix_caches_release_memory() wiring
# ---------------------------------------------------------------------------


def _evict_registered_prefix_caches_lazy(target_bytes: int, **kwargs: Any) -> int:
    """Lazy-import optional hybrid_prefix_cache eviction so llm_streaming_controls stays standalone."""
    try:
        from comfy.hybrid_prefix_cache import evict_registered_prefix_caches
    except ImportError:
        return 0
    return int(evict_registered_prefix_caches(target_bytes, **kwargs))


def _vbars_prefix_cache_release_hook(
    target_bytes: int, device: Optional[Any] = None
) -> int:
    if device is not None:
        return _evict_registered_prefix_caches_lazy(target_bytes, device=device)
    device_type = "cuda" if torch.cuda.is_available() else None
    return _evict_registered_prefix_caches_lazy(target_bytes, device_type=device_type)


def releasable_streaming_memory_bytes(device: Optional[Any] = None) -> int:
    """Return total physically releasable bytes across registered prefix caches and unpinned VMM slabs."""
    total = 0
    try:
        from comfy.hybrid_prefix_cache import registered_prefix_cache_bytes

        total += max(0, int(registered_prefix_cache_bytes(device=device)))
    except Exception:
        pass
    try:
        from comfy.vmm_slab_patcher import vbars_releasable_bytes

        total += max(0, int(vbars_releasable_bytes(device=device)))
    except Exception:
        pass
    return total


def _model_management_pressure_reclaim(
    target_bytes: Optional[int] = None,
    device: Optional[Any] = None,
) -> int:
    """Device-scoped pressure callback invoked by ``soft_empty_cache()`` and ``free_memory()``."""
    freed = 0
    want = (1 << 62) if target_bytes is None else max(0, int(target_bytes))
    if want <= 0:
        return 0
    try:
        if device is not None:
            freed += max(0, int(_evict_registered_prefix_caches_lazy(want, device=device)))
        else:
            freed += max(0, int(_evict_registered_prefix_caches_lazy(want)))
    except Exception:
        logger.debug("Prefix cache pressure reclaim failed", exc_info=True)

    rem = want - freed
    if rem > 0:
        try:
            from comfy.vmm_slab_patcher import vbars_free

            freed += max(0, int(vbars_free(rem, device=device)))
        except Exception:
            logger.debug("VBAR pressure reclaim failed", exc_info=True)

    try:
        from comfy.aimdo_io_bridge import AimdoBatchFileReader

        dev_idx = -1
        if isinstance(device, int):
            dev_idx = int(device)
        elif isinstance(device, torch.device) and device.type == "cuda":
            dev_idx = int(device.index if device.index is not None else 0)
        AimdoBatchFileReader().reclaim_staging(dev_idx)
    except Exception:
        pass
    return freed


def register_prefix_cache_vbars_hook() -> None:
    """Wire prefix cache + VBAR pressure reclamation into ``vbars_free`` and ``model_management``."""
    try:
        from comfy.vmm_slab_patcher import register_vbars_free_hook

        register_vbars_free_hook(_vbars_prefix_cache_release_hook)
    except ImportError:
        pass
    if hasattr(comfy.model_management, "register_memory_pressure_callback"):
        comfy.model_management.register_memory_pressure_callback(
            _model_management_pressure_reclaim,
            releasable_streaming_memory_bytes,
        )


def unregister_prefix_cache_vbars_hook() -> None:
    """Remove prefix cache + VBAR pressure hooks from ``vbars_free`` and ``model_management``."""
    try:
        from comfy.vmm_slab_patcher import unregister_vbars_free_hook

        unregister_vbars_free_hook(_vbars_prefix_cache_release_hook)
    except ImportError:
        pass
    if hasattr(comfy.model_management, "unregister_memory_pressure_callback"):
        comfy.model_management.unregister_memory_pressure_callback(
            _model_management_pressure_reclaim
        )


# Register model_management pressure callback on import so soft_empty_cache() reclaims slabs/caches.
if hasattr(comfy.model_management, "register_memory_pressure_callback"):
    comfy.model_management.register_memory_pressure_callback(
        _model_management_pressure_reclaim,
        releasable_streaming_memory_bytes,
    )


install_vbars_prefix_cache_hook = register_prefix_cache_vbars_hook
uninstall_vbars_prefix_cache_hook = unregister_prefix_cache_vbars_hook


# ---------------------------------------------------------------------------
# Sampling, lm_head dispatch, and streaming session with interrupt unwind
# ---------------------------------------------------------------------------


def _normalize_seed_int64(seed: int) -> int:
    """Fold/mask arbitrary integer seeds (including uint64 ComfyUI seeds) into signed int64 >= 0."""
    return int(seed) & 0x7FFFFFFFFFFFFFFF


@dataclass
class SamplingConfig:
    """In-graph T=0 / T>0 sampling and 8-bit ``lm_head`` dispatch configuration."""

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 42
    lm_head_mode: str = "auto"
    allow_experimental_approx_head: bool = False
    repetition_penalty: float = 1.0
    logit_bias: Optional[dict[int, float]] = None

    def __post_init__(self) -> None:
        temp = float(self.temperature)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"temperature must be finite and >= 0.0, got {self.temperature!r}")
        tp = float(self.top_p)
        if not math.isfinite(tp) or tp <= 0.0 or tp > 1.0:
            raise ValueError(f"top_p must be finite and in (0.0, 1.0], got {self.top_p!r}")
        if int(self.top_k) < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k!r}")
        rp = float(self.repetition_penalty)
        if not math.isfinite(rp) or rp <= 0.0:
            raise ValueError(
                f"repetition_penalty must be finite and > 0.0, got {self.repetition_penalty!r}"
            )
        if (
            not isinstance(self.lm_head_mode, str)
            or self.lm_head_mode.strip().lower() not in ALLOWED_LM_HEAD_MODES
        ):
            raise ValueError(
                f"Unsupported lm_head_mode: {self.lm_head_mode!r}; expected one of {ALLOWED_LM_HEAD_MODES}"
            )


@dataclass
class StreamStepMetrics:
    step_idx: int
    token_id: int
    sampling_mode: str
    lm_head_dispatch: str
    decode_us: float
    tokenizer_us: float
    callback_us: float
    total_step_us: float


class _FallbackTokenizer:
    def __init__(self) -> None:
        self.backend = "fallback_ascii"

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(32 + (int(i) % 95)) for i in ids)


def _discover_tokenizer_candidates(tokenizer_path: Optional[str | Path]) -> list[Path]:
    """Resolve explicit ``tokenizer.json`` path from arg or ``COMFY_LLM_TOKENIZER_PATH`` env."""
    if tokenizer_path:
        return [Path(tokenizer_path)]
    candidates: list[Path] = []
    env_path = os.environ.get(LLM_TOKENIZER_PATH_ENV)
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    return candidates


def load_llm_tokenizer(
    tokenizer_path: Optional[str | Path] = None,
    *,
    allow_fallback_tokenizer: bool = False,
) -> tuple[Any, str]:
    """Load an explicit Rust ``tokenizers.Tokenizer`` file.

    Raises clearly if no tokenizer path is provided or loading fails, unless
    ``allow_fallback_tokenizer=True`` is explicitly requested (e.g. unit tests).
    """
    candidates = _discover_tokenizer_candidates(tokenizer_path)
    if not candidates:
        if allow_fallback_tokenizer:
            return _FallbackTokenizer(), "fallback_ascii"
        raise ValueError(
            "An explicit tokenizer, tokenizer_path, or COMFY_LLM_TOKENIZER_PATH is required "
            "(pass allow_fallback_tokenizer=True only for unit tests)."
        )

    last_err: Optional[BaseException] = None
    try:
        from tokenizers import Tokenizer  # type: ignore
    except Exception as exc:
        if allow_fallback_tokenizer:
            return _FallbackTokenizer(), "fallback_ascii"
        raise RuntimeError("The 'tokenizers' package is required to load tokenizer.json") from exc

    for cand in candidates:
        if not cand.exists():
            last_err = FileNotFoundError(f"Tokenizer file not found: {cand}")
            continue
        try:
            tok = Tokenizer.from_file(str(cand))
            return tok, f"rust_tokenizers:{cand}"
        except Exception as exc:
            last_err = exc

    if allow_fallback_tokenizer:
        return _FallbackTokenizer(), "fallback_ascii"
    if isinstance(last_err, FileNotFoundError):
        raise last_err
    raise RuntimeError(f"Failed to load tokenizer from {candidates!r}: {last_err}") from last_err


def resolve_lm_head_dispatch(cfg: SamplingConfig) -> dict[str, Any]:
    """Resolve 8-bit ``lm_head`` dispatch (``fp8_exact`` for T=0, ``int8_exact`` for T>0)."""
    temp = float(cfg.temperature)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {cfg.temperature!r}")
    if not isinstance(cfg.lm_head_mode, str):
        raise ValueError(
            f"Unsupported lm_head_mode: {cfg.lm_head_mode!r}; expected one of {ALLOWED_LM_HEAD_MODES}"
        )
    mode = cfg.lm_head_mode.strip().lower()
    if mode not in ALLOWED_LM_HEAD_MODES:
        raise ValueError(
            f"Unsupported lm_head_mode: {cfg.lm_head_mode!r}; expected one of {ALLOWED_LM_HEAD_MODES}"
        )
    if mode == "approx_top_p32":
        if not cfg.allow_experimental_approx_head:
            raise ValueError(
                "approx_top_p32 is disabled by default; use auto (8-bit fp8_exact for T=0 / "
                "int8_exact for T>0) or set allow_experimental_approx_head=True."
            )
        return {
            "mode": "approx_top_p32",
            "precision_bits": 8,
            "pin_top_k": 0,
            "experimental_override": True,
        }
    if mode == "fp8_exact":
        return {
            "mode": "fp8_exact",
            "precision_bits": 8,
            "pin_top_k": 0,
            "experimental_override": False,
        }
    if mode == "int8_exact":
        return {
            "mode": "int8_exact",
            "precision_bits": 8,
            "pin_top_k": 3,
            "experimental_override": False,
        }
    if mode == "bf16_full":
        return {
            "mode": "bf16_full",
            "precision_bits": 16,
            "pin_top_k": 0,
            "experimental_override": False,
        }
    # mode == "auto" -> 8-bit default
    if temp <= 0.0:
        return {
            "mode": "fp8_exact",
            "precision_bits": 8,
            "pin_top_k": 0,
            "experimental_override": False,
        }
    return {
        "mode": "int8_exact",
        "precision_bits": 8,
        "pin_top_k": 3,
        "experimental_override": False,
    }


@dataclass
class SamplerParams:
    """User-facing sampler parameters mapped to kernel routing flags."""

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    logit_bias: Optional[dict[int, float]] = None
    return_logprobs: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        temp = float(self.temperature)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"temperature must be finite and >= 0.0, got {self.temperature!r}")
        tp = float(self.top_p)
        if not math.isfinite(tp) or tp <= 0.0 or tp > 1.0:
            raise ValueError(f"top_p must be finite and in (0.0, 1.0], got {self.top_p!r}")
        if int(self.top_k) < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k!r}")
        rp = float(self.repetition_penalty)
        if not math.isfinite(rp) or rp <= 0.0:
            raise ValueError(
                f"repetition_penalty must be finite and > 0.0, got {self.repetition_penalty!r}"
            )

    def to_sampling_config(self, lm_head_mode: str = "auto") -> SamplingConfig:
        return SamplingConfig(
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            seed=self.seed,
            lm_head_mode=lm_head_mode,
            repetition_penalty=self.repetition_penalty,
            logit_bias=dict(self.logit_bias) if self.logit_bias else None,
        )


def resolve_sampler_flags(params: SamplerParams) -> dict[str, Any]:
    """Map :class:`SamplerParams` to full-vocab fallback and speculative verification flags."""
    temp = float(params.temperature)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {params.temperature!r}")
    reasons: list[str] = []
    if params.logit_bias:
        reasons.append("logit_bias")
    if float(params.repetition_penalty) != 1.0:
        reasons.append("repetition_penalty")
    if bool(params.return_logprobs):
        reasons.append("return_logprobs")
    if int(params.top_k) > K_KEEP_MAX:
        reasons.append(f"top_k_gt_{K_KEEP_MAX}")
    use_zero_mat = temp > 0.0
    return {
        "center_seed_fallback": CENTER_SEED_FALLBACK_FULL_VOCAB if reasons else None,
        "fallback_reasons": reasons,
        "use_zero_mat_verify": use_zero_mat,
        "verify_mode": VERIFY_ZERO_MAT_STOCHASTIC if use_zero_mat else VERIFY_GREEDY_EXACT,
        "distribution_exact_not_sample_identical": use_zero_mat,
        "q_le_0_guard": use_zero_mat,
        "greedy_parity_gate_eligible": not use_zero_mat,
    }


def sample_token_ingraph(
    logits: torch.Tensor,
    cfg: SamplingConfig,
    rng_state: Optional[torch.Tensor] = None,
    *,
    generator: Optional[torch.Generator] = None,
    past_tokens: Optional[Sequence[int]] = None,
) -> tuple[torch.Tensor, str]:
    """In-graph T=0 / T>0 sampling dispatch with repetition_penalty, logit_bias, and Generator RNG."""
    temp = float(cfg.temperature)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {cfg.temperature!r}")

    work = logits.to(torch.float32)
    rp = float(cfg.repetition_penalty)
    if rp != 1.0 and past_tokens:
        vocab = work.shape[-1]
        seen = sorted({int(t) for t in past_tokens if 0 <= int(t) < vocab})
        if seen:
            work = work.clone()
            idx_t = torch.tensor(seen, device=work.device, dtype=torch.long)
            selected = work.index_select(-1, idx_t)
            penalized = torch.where(selected < 0.0, selected * rp, selected / rp)
            work.index_copy_(-1, idx_t, penalized)

    if cfg.logit_bias:
        vocab = work.shape[-1]
        if work is logits:
            work = work.clone()
        elif work.data_ptr() == logits.data_ptr():
            work = work.clone()
        for tok_id, bias in cfg.logit_bias.items():
            tid = int(tok_id)
            if 0 <= tid < vocab:
                work[..., tid] = work[..., tid] + float(bias)

    if temp <= 0.0:
        return torch.argmax(work, dim=-1), "greedy_t0"

    scaled = work / temp
    if cfg.top_k > 0 and cfg.top_k < scaled.shape[-1]:
        top_vals, top_idx = torch.topk(scaled, cfg.top_k, dim=-1)
        masked = torch.full_like(scaled, float("-inf"))
        scaled = masked.scatter_(-1, top_idx, top_vals)

    if 0.0 < cfg.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        shifted_cum = torch.cat(
            [torch.zeros_like(cum_probs[..., :1]), cum_probs[..., :-1]], dim=-1
        )
        mask = shifted_cum >= float(cfg.top_p)
        mask[..., 0] = False
        sorted_logits = torch.where(
            mask, torch.full_like(sorted_logits, float("-inf")), sorted_logits
        )
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)

    gen = generator
    if gen is None and rng_state is not None:
        seed_val = _normalize_seed_int64(int(rng_state.reshape(-1)[0].item()))
        rng_state.add_(1)
        try:
            gen = torch.Generator(device=scaled.device).manual_seed(seed_val)
        except Exception:
            gen = torch.Generator(device="cpu").manual_seed(seed_val)

    if gen is not None:
        u = torch.rand(
            scaled.shape,
            generator=gen,
            device=gen.device,
            dtype=torch.float32,
        ).to(scaled.device)
    else:
        u = torch.rand(scaled.shape, device=scaled.device, dtype=torch.float32)
    u = u.clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    tok = torch.argmax(scaled + gumbel, dim=-1)
    return tok, "stochastic_t_gt_0"


class LlmStreamingSession:
    """ComfyUI-native streaming decode session with mid-step interrupt preemption.

    Calls :func:`comfy.model_management.throw_exception_if_processing_interrupted`
    on every decode step. On :class:`comfy.model_management.InterruptProcessingException`,
    synchronizes CUDA, frees all active KV slots, optionally unmaps VMM pages,
    records partial output on :attr:`last_partial_result`, and re-raises by default.
    """

    def __init__(
        self,
        *,
        max_kv_slots: int = 4096,
        tokenizer: Optional[Any] = None,
        tokenizer_path: Optional[str | Path] = None,
        allow_fallback_tokenizer: bool = False,
        vmm_patcher: Optional[Any] = None,
        prefix_cache: Optional[Any] = None,
        graph_scheduler: Optional[Any] = None,
        interrupt_checker: Optional[Callable[[], None]] = None,
    ) -> None:
        self.max_kv_slots = int(max_kv_slots)
        self.active_kv_slots: int = 0
        if tokenizer is not None:
            self.tokenizer = tokenizer
            self.tokenizer_backend = str(getattr(tokenizer, "backend", type(tokenizer).__name__))
        else:
            self.tokenizer, self.tokenizer_backend = load_llm_tokenizer(
                tokenizer_path, allow_fallback_tokenizer=allow_fallback_tokenizer
            )
        self._vmm_patcher = vmm_patcher
        self.prefix_cache = prefix_cache
        self._graph_scheduler = graph_scheduler
        if prefix_cache is not None:
            register_prefix_cache_vbars_hook()
        self._interrupt_checker = (
            interrupt_checker
            if interrupt_checker is not None
            else comfy.model_management.throw_exception_if_processing_interrupted
        )
        self._session_lock = threading.Lock()
        self._active_generation: bool = False
        self._cancel_event: Optional[threading.Event] = None
        self.interrupted: bool = False
        self.last_interrupt_exception: Optional[BaseException] = None
        self.last_interrupt_summary: Optional[dict[str, str]] = None
        self.last_partial_result: Optional[dict[str, Any]] = None
        self.last_unwind_ms: float = 0.0
        self.generated_tokens: list[int] = []
        self.step_metrics: list[StreamStepMetrics] = []

    def cancel(self) -> None:
        """Request cancellation for the active generation on this session only."""
        ev = self._cancel_event
        if ev is not None:
            ev.set()

    def close(self) -> None:
        """Release owned graph handles and clear transient references."""
        self.active_kv_slots = 0
        self.last_interrupt_exception = None
        self.last_interrupt_summary = None
        self.last_partial_result = None
        if self._graph_scheduler is not None:
            try:
                self._graph_scheduler.invalidate()
            except Exception:
                logger.debug("Graph scheduler invalidate failed on session close", exc_info=True)
        self._graph_scheduler = None

    @staticmethod
    def _make_traceback_free_exception(exc: BaseException) -> BaseException:
        """Build a traceback-free copy of ``exc`` so stack-frame CUDA tensors are never retained."""
        msg = str(exc)
        try:
            clean = type(exc)(msg)
        except Exception:
            clean = RuntimeError(f"{type(exc).__name__}: {msg}")
        clean.__traceback__ = None
        clean.__cause__ = None
        clean.__context__ = None
        return clean

    def _unwind_on_interrupt(
        self,
        exc: BaseException,
        *,
        release_vmm_on_interrupt: bool = False,
    ) -> float:
        t0 = time.perf_counter()
        self.interrupted = True
        self.last_interrupt_summary = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        # Store traceback-free exception so local CUDA tensors from the interrupted frame
        # are immediately eligible for garbage collection.
        self.last_interrupt_exception = self._make_traceback_free_exception(exc)
        self.active_kv_slots = 0
        try:
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
            if self._graph_scheduler is not None:
                try:
                    self._graph_scheduler.invalidate()
                except Exception:
                    logger.debug("Graph scheduler invalidate failed during unwind", exc_info=True)
            if release_vmm_on_interrupt and self._vmm_patcher is not None:
                try:
                    self._vmm_patcher.partially_unload(
                        self._vmm_patcher.offload_device,
                        self._vmm_patcher.loaded_size(),
                    )
                except Exception:
                    logger.warning("VMM unload failed during interrupt unwind", exc_info=True)
        finally:
            self.last_unwind_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_unwind_ms

    def stream_generate(
        self,
        step_logits_fn: Callable[[int], torch.Tensor],
        *,
        max_new_tokens: int,
        sampling: Optional[SamplingConfig] = None,
        on_token: Optional[Callable[[int, str, dict[str, Any]], None]] = None,
        release_vmm_on_interrupt: bool = False,
        raise_on_interrupt: bool = True,
        device: Optional[torch.device] = None,
        sampler_params: Optional[SamplerParams] = None,
        cancel_event: Optional[threading.Event] = None,
        enforce_kv_capacity: bool = False,
        stop_tokens: Optional[Sequence[int]] = None,
    ) -> dict[str, Any]:
        """Run token-by-token streaming generation honoring ComfyUI and request-local interrupts."""
        if sampling is not None and sampler_params is not None:
            raise ValueError("Pass either 'sampling' or 'sampler_params', not both.")
        if sampler_params is not None:
            cfg = sampler_params.to_sampling_config()
            sampler_flags = resolve_sampler_flags(sampler_params)
        else:
            cfg = sampling or SamplingConfig(temperature=0.0)
            sampler_flags = resolve_sampler_flags(
                SamplerParams(
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    repetition_penalty=cfg.repetition_penalty,
                    logit_bias=cfg.logit_bias,
                    seed=cfg.seed,
                )
            )
        lm_dispatch = resolve_lm_head_dispatch(cfg)

        with self._session_lock:
            if self._active_generation:
                raise RuntimeError(
                    "Concurrent stream_generate() on the same LlmStreamingSession is not allowed."
                )
            self._active_generation = True
            req_cancel = cancel_event if cancel_event is not None else threading.Event()
            self._cancel_event = req_cancel

        self.interrupted = False
        self.last_interrupt_exception = None
        self.last_interrupt_summary = None
        self.last_partial_result = None
        self.last_unwind_ms = 0.0
        self.generated_tokens.clear()
        self.step_metrics.clear()

        seed_i64 = _normalize_seed_int64(cfg.seed)
        generator: Optional[torch.Generator] = None
        stop_set = {int(s) for s in stop_tokens} if stop_tokens is not None else set()
        emitted_parts: list[str] = []
        window_emitted: str = ""
        decode_window: list[int] = []
        _DECODE_WINDOW_MAX = 16
        _DECODE_WINDOW_KEEP = 8

        try:
            for step_idx in range(int(max_new_tokens)):
                t_step0 = time.perf_counter()
                try:
                    if req_cancel.is_set():
                        raise comfy.model_management.InterruptProcessingException()
                    self._interrupt_checker()

                    if self.active_kv_slots >= self.max_kv_slots:
                        if enforce_kv_capacity:
                            break
                    else:
                        self.active_kv_slots += 1

                    t_dec0 = time.perf_counter()
                    logits = step_logits_fn(step_idx)
                    if generator is None:
                        try:
                            generator = torch.Generator(device=logits.device).manual_seed(seed_i64)
                        except Exception:
                            generator = torch.Generator(device="cpu").manual_seed(seed_i64)
                    tok_tensor, mode = sample_token_ingraph(
                        logits,
                        cfg,
                        generator=generator,
                        past_tokens=self.generated_tokens,
                    )
                    tok_id = int(tok_tensor.item())
                    decode_us = (time.perf_counter() - t_dec0) * 1e6

                    t_tok0 = time.perf_counter()
                    decode_window.append(tok_id)
                    full_text = self.tokenizer.decode(decode_window, skip_special_tokens=True)
                    is_last_step = step_idx == (max_new_tokens - 1)
                    safe_text = full_text if is_last_step else full_text.rstrip("\ufffd")
                    if safe_text.startswith(window_emitted):
                        text = safe_text[len(window_emitted) :]
                    else:
                        text = (
                            safe_text[len(window_emitted) :]
                            if len(safe_text) >= len(window_emitted)
                            else ""
                        )
                    tokenizer_us = (time.perf_counter() - t_tok0) * 1e6

                    metrics = {
                        "step_idx": step_idx,
                        "token_id": tok_id,
                        "sampling_mode": mode,
                        "lm_head_dispatch": lm_dispatch["mode"],
                        "decode_us": decode_us,
                        "tokenizer_us": tokenizer_us,
                        "active_kv_slots": self.active_kv_slots,
                    }

                    t_cb0 = time.perf_counter()
                    if on_token is not None:
                        on_token(tok_id, text, metrics)
                    callback_us = (time.perf_counter() - t_cb0) * 1e6
                    total_step_us = (time.perf_counter() - t_step0) * 1e6

                    # Commit emitted text, decode window, and token ID atomically after on_token
                    # succeeds so an InterruptProcessingException from on_token leaves a consistent prefix.
                    if text:
                        window_emitted = safe_text
                        emitted_parts.append(text)
                    if len(decode_window) >= _DECODE_WINDOW_MAX and not full_text.endswith("\ufffd"):
                        decode_window = decode_window[-_DECODE_WINDOW_KEEP:]
                        window_emitted = self.tokenizer.decode(
                            decode_window, skip_special_tokens=True
                        ).rstrip("\ufffd")

                    self.generated_tokens.append(tok_id)
                    self.step_metrics.append(
                        StreamStepMetrics(
                            step_idx=step_idx,
                            token_id=tok_id,
                            sampling_mode=mode,
                            lm_head_dispatch=lm_dispatch["mode"],
                            decode_us=decode_us,
                            tokenizer_us=tokenizer_us,
                            callback_us=callback_us,
                            total_step_us=total_step_us,
                        )
                    )
                    if tok_id in stop_set:
                        break
                except comfy.model_management.InterruptProcessingException as exc:
                    unwind_ms = self._unwind_on_interrupt(
                        exc, release_vmm_on_interrupt=release_vmm_on_interrupt
                    )
                    partial = {
                        "completed": False,
                        "interrupted": True,
                        "exception_type": type(exc).__name__,
                        "tokens_emitted": len(self.generated_tokens),
                        "text_emitted": "".join(emitted_parts),
                        "active_kv_slots": self.active_kv_slots,
                        "unwind_ms": unwind_ms,
                        "lm_head_dispatch": lm_dispatch["mode"],
                        "tokenizer_backend": self.tokenizer_backend,
                        "sampler_flags": sampler_flags,
                    }
                    self.last_partial_result = partial
                    if raise_on_interrupt:
                        raise
                    return partial

            # Flush any pending undecoded suffix (e.g. literal trailing U+FFFD or
            # incomplete byte-fallback UTF-8 sequence) at normal generation completion.
            if decode_window:
                final_full = self.tokenizer.decode(decode_window, skip_special_tokens=True)
                if final_full.startswith(window_emitted):
                    trailing = final_full[len(window_emitted) :]
                else:
                    trailing = (
                        final_full[len(window_emitted) :]
                        if len(final_full) >= len(window_emitted)
                        else ""
                    )
                if trailing:
                    emitted_parts.append(trailing)
                    window_emitted = final_full
        finally:
            self.active_kv_slots = 0
            with self._session_lock:
                self._active_generation = False
                self._cancel_event = None

        return {
            "completed": True,
            "interrupted": False,
            "exception_type": None,
            "tokens_emitted": len(self.generated_tokens),
            "text_emitted": "".join(emitted_parts),
            "active_kv_slots": self.active_kv_slots,
            "unwind_ms": 0.0,
            "lm_head_dispatch": lm_dispatch["mode"],
            "tokenizer_backend": self.tokenizer_backend,
            "sampler_flags": sampler_flags,
        }


# ---------------------------------------------------------------------------
# Finite-fp16 KV Clamp (default ON) & MoE Quantization Dispatch
# ---------------------------------------------------------------------------


def clamp_kv_finite_fp16(
    kv: torch.Tensor,
    *,
    enabled: bool = True,
    clamp_max: float = FP16_FINITE_MAX,
) -> torch.Tensor:
    """Finite-fp16 KV clamp guard (default ON).

    Sanitizes ``NaN`` to ``0.0`` and clamps ``+-inf`` / large outliers to
    ``[-eff_lim, +eff_lim]`` before INT8 per-group-64 scale computation so neither
    ``NaN`` nor ``inf`` fp16 scales can poison whole 64-element KV groups via
    ``0 * inf = NaN``. For ``torch.bfloat16``, caps ``eff_lim`` at ``65280.0``
    (largest bf16 value ``<= 65504.0``, eliminating ``65504 -> 65536 -> fp16 inf``).
    """
    if not enabled:
        return kv
    lim = _validate_positive_float_not_bool(clamp_max, "clamp_max", max_val=FP16_FINITE_MAX)
    eff_lim = min(lim, BF16_FP16_SAFE_MAX) if kv.dtype == torch.bfloat16 else lim
    if kv.is_floating_point():
        cleaned = torch.nan_to_num(kv, nan=0.0, posinf=eff_lim, neginf=-eff_lim)
        return torch.clamp(cleaned, min=-eff_lim, max=eff_lim)
    cleaned = torch.nan_to_num(kv.to(torch.float32), nan=0.0, posinf=eff_lim, neginf=-eff_lim)
    return torch.clamp(cleaned, min=-eff_lim, max=eff_lim).to(kv.dtype)


def quantize_kv_int8_group64(
    kv: torch.Tensor,
    *,
    clamp_finite_fp16: bool = True,
    clamp_max: float = FP16_FINITE_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-group-64 INT8 KV quantizer (format ``int8_group64_fp16``).

    Matches comfy-kitchen K2's finite-fp16 scale ceiling (``515.5``) so
    ``127 * scale_fp16 <= 65468.5 <= 65504.0`` and dequantization never overflows FP16.
    Returns ``(q_int8, scale_fp16)`` where ``kv`` has last dimension divisible by 64.
    """
    if kv.shape[-1] % 64 != 0:
        raise ValueError(f"Last dimension must be divisible by 64, got shape {tuple(kv.shape)}")
    lim = _validate_positive_float_not_bool(clamp_max, "clamp_max", max_val=FP16_FINITE_MAX)
    eff_lim = min(lim, BF16_FP16_SAFE_MAX) if kv.dtype == torch.bfloat16 else lim
    v = kv.to(torch.float32).reshape(-1, 64)
    if clamp_finite_fp16:
        v = torch.nan_to_num(v, nan=0.0, posinf=eff_lim, neginf=-eff_lim)
        v = torch.clamp(v, min=-eff_lim, max=eff_lim)
    else:
        max_unclamped = FP16_GROUP64_MAX_SCALE * 127.0
        v = torch.nan_to_num(v, nan=0.0, posinf=max_unclamped, neginf=-max_unclamped)
    amax = v.abs().amax(dim=-1)
    # Cap at 515.5 (matching kitchen K2) so scale_fp16 * 127 never rounds up to 516.0 * 127 = 65532 -> inf.
    scale_f32 = (amax * (1.0 / 127.0)).clamp(max=FP16_GROUP64_MAX_SCALE)
    scale_f32 = torch.where(
        (amax > 0.0) & (scale_f32 < FP16_MIN_POSITIVE_SCALE),
        torch.full_like(scale_f32, FP16_MIN_POSITIVE_SCALE),
        scale_f32,
    )
    scale_fp16 = scale_f32.to(torch.float16).clamp(max=FP16_GROUP64_MAX_SCALE)
    scale_rt = scale_fp16.to(torch.float32)
    inv_scale = torch.where(scale_rt > 0.0, 1.0 / scale_rt, torch.zeros_like(scale_rt))
    q = torch.round(torch.clamp(v * inv_scale.unsqueeze(-1), -127.0, 127.0)).to(torch.int8)
    return q.reshape(kv.shape), scale_fp16.reshape(kv.shape[:-1] + (kv.shape[-1] // 64,))


def quantize_kv_int8_butterfly(
    kv: torch.Tensor,
    *,
    clamp_finite: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize KV directly into Butterfly GQA format (``int8_butterfly_per_token_fp32``).

    Packs 4 consecutive INT8 channels into little-endian INT32 words:
      - Input: ``[..., D]`` (e.g. ``[H, T, 256]``), ``D % 4 == 0``
      - Output: ``(packed_int32 [..., D // 4], scale_fp32 [...])``
    """
    if kv.ndim < 2 or kv.shape[-1] % 4 != 0:
        raise ValueError(
            f"Butterfly INT8 KV requires ndim >= 2 and last dim divisible by 4, got shape {tuple(kv.shape)}"
        )
    v = kv.to(torch.float32)
    if clamp_finite:
        v = torch.nan_to_num(v, nan=0.0, posinf=FP16_FINITE_MAX, neginf=-FP16_FINITE_MAX)
        v = torch.clamp(v, min=-FP16_FINITE_MAX, max=FP16_FINITE_MAX)
    amax = v.abs().amax(dim=-1)
    scale_fp32 = amax * (1.0 / 127.0)
    inv_scale = torch.where(scale_fp32 > 0.0, 1.0 / scale_fp32, torch.zeros_like(scale_fp32))
    q_i8 = torch.round(torch.clamp(v * inv_scale.unsqueeze(-1), -127.0, 127.0)).to(torch.int8)
    packed_i32 = q_i8.contiguous().view(torch.int32)
    return packed_i32, scale_fp32.contiguous()


def dequantize_kv_int8_butterfly(
    packed_int32: torch.Tensor,
    scale_fp32: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize Butterfly ``(packed_int32 [..., D // 4], scale_fp32 [...])`` KV back to float."""
    if packed_int32.dtype != torch.int32:
        raise ValueError(f"Expected packed_int32 dtype torch.int32, got {packed_int32.dtype}")
    if scale_fp32.dtype != torch.float32:
        raise ValueError(f"Expected scale_fp32 dtype torch.float32, got {scale_fp32.dtype}")
    if packed_int32.shape[:-1] != scale_fp32.shape:
        raise ValueError(
            f"Shape mismatch: packed_int32 {tuple(packed_int32.shape)} vs scale_fp32 {tuple(scale_fp32.shape)}"
        )
    q_i8 = packed_int32.contiguous().view(torch.int8)
    out = q_i8.to(torch.float32) * scale_fp32.unsqueeze(-1)
    return out.to(out_dtype)


def quantize_kv_by_format(
    kv: torch.Tensor,
    *,
    format_id: str = KV_FORMAT_INT8_GROUP64_FP16,
    clamp_finite_fp16: bool = True,
    clamp_max: float = FP16_FINITE_MAX,
) -> tuple[torch.Tensor, Optional[torch.Tensor], str]:
    """Dispatch KV quantization by explicit format ID so incompatible layouts never collide."""
    if format_id == KV_FORMAT_FLOAT:
        out = clamp_kv_finite_fp16(kv, enabled=clamp_finite_fp16, clamp_max=clamp_max)
        return out, None, KV_FORMAT_FLOAT
    if format_id == KV_FORMAT_INT8_GROUP64_FP16:
        q, sc = quantize_kv_int8_group64(
            kv, clamp_finite_fp16=clamp_finite_fp16, clamp_max=clamp_max
        )
        return q, sc, KV_FORMAT_INT8_GROUP64_FP16
    if format_id == KV_FORMAT_INT8_BUTTERFLY_PER_TOKEN_FP32:
        packed, sc = quantize_kv_int8_butterfly(kv, clamp_finite=clamp_finite_fp16)
        return packed, sc, KV_FORMAT_INT8_BUTTERFLY_PER_TOKEN_FP32
    raise ValueError(
        f"Unsupported KV format_id: {format_id!r}; expected one of {ALLOWED_KV_FORMATS}"
    )


def detect_comfy_kitchen_nvfp4() -> bool:
    """Return True if ``comfy_kitchen`` is importable and exposes ``scaled_mm_nvfp4``."""
    try:
        import comfy_kitchen  # type: ignore

        return callable(getattr(comfy_kitchen, "scaled_mm_nvfp4", None))
    except Exception:
        return False


def resolve_comfy_kitchen_nvrtc_op(
    op_name: str,
    device: Optional[Any] = None,
) -> Optional[Callable[..., Any]]:
    """Resolve an optional ``comfy_kitchen`` op (top-level or NVRTC backend) safely.

    Returns ``None`` on older ``comfy-kitchen`` wheels or disabled backends so callers
    can always fall back cleanly to PyTorch without raising ``ImportError`` or
    ``AttributeError``.
    """
    try:
        import comfy_kitchen as ck_mod  # type: ignore
    except Exception:
        return None
    fn = getattr(ck_mod, op_name, None)
    if callable(fn):
        return fn
    reg = getattr(ck_mod, "registry", None)
    if reg is None:
        return None
    is_cuda = device is not None and torch.device(device).type == "cuda"
    backend = "nvrtc_cuda" if is_cuda else "nvrtc_cpu"
    try:
        if reg.is_available(backend):
            return reg.get_implementation(op_name, backend=backend)
    except Exception:
        return None
    return None


def detect_nvrtc_llm_kernels(device: Optional[Any] = None) -> dict[str, bool]:
    """Probe availability of optional ``comfy_kitchen`` NVRTC LLM acceleration ops."""
    op_names = (
        "quant_act_g32_i8",
        "w8a8_g32_dp4a_dense",
        "w8a8_imma_dense",
        "gqa_d256_sink_merge_bf16",
        "qsa_gqa_d256_i8_prefill",
        "mt8_butterfly_gqa_d256_int8",
        "device_route_compact_256",
    )
    return {name: (resolve_comfy_kitchen_nvrtc_op(name, device=device) is not None) for name in op_names}


def _gqa_causal_fp32_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    start: int,
    scale: float,
) -> torch.Tensor:
    """Exact FP32 causal GQA attention for ``q [M, H_q, D]`` against ``k, v [H_kv, S, D]``."""
    m, h_q, _ = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    h_kv, s = int(k.shape[0]), int(k.shape[1])
    if m == 0 or s == 0:
        return torch.zeros_like(q)
    gqa = h_q // h_kv
    qf = q.float()
    kf = k.float().repeat_interleave(gqa, dim=0)
    vf = v.float().repeat_interleave(gqa, dim=0)
    scores = torch.einsum("mhd,hsd->mhs", qf, kf) * scale
    k_pos = torch.arange(s, device=q.device).unsqueeze(0)
    q_pos = (int(start) + torch.arange(m, device=q.device)).unsqueeze(1)
    scores = scores.masked_fill((k_pos > q_pos).unsqueeze(1), float("-inf"))
    m_max = scores.amax(dim=-1, keepdim=True)
    safe_m = torch.where(torch.isfinite(m_max), m_max, torch.zeros_like(m_max))
    w = torch.where(torch.isfinite(scores), torch.exp(scores - safe_m), torch.zeros_like(scores))
    denom = w.sum(dim=-1, keepdim=True)
    p = torch.where(denom > 0.0, w / denom.clamp_min(1e-38), torch.zeros_like(w))
    return torch.einsum("mhs,hsd->mhd", p, vf).to(dtype=q.dtype)


_OP_ACCEPTS_KV_LEN_CACHE: dict[int, bool] = {}


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    if fn is None:
        return False
    key = id(fn)
    cached = _OP_ACCEPTS_KV_LEN_CACHE.get(key) if kwarg == "kv_len" else None
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(fn)
        ok = kwarg in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except Exception:
        ok = False
    if kwarg == "kv_len":
        _OP_ACCEPTS_KV_LEN_CACHE[key] = ok
    return ok


def gqa_d256_int8_sink5_attention(
    q: torch.Tensor,
    k_sink: torch.Tensor,
    v_sink: torch.Tensor,
    k_i8: Optional[torch.Tensor] = None,
    k_sc: Optional[torch.Tensor] = None,
    v_i8: Optional[torch.Tensor] = None,
    v_sc: Optional[torch.Tensor] = None,
    *,
    start: int = 0,
    scale: Optional[float] = None,
    kv_len: Optional[int] = None,
    use_kernels: bool = True,
    counters: Optional[Any] = None,
) -> torch.Tensor:
    """Fused BF16/FP16 sink-prefix + INT8 tail GQA attention (``D == 256`` accelerated).

    Supports strided preallocated INT8 KV buffers via ``kv_len`` (eliminating active-tail
    contiguous copies when kitchen supports ``kv_len``), stage-1-only prefill before
    ``gqa_d256_sink_merge_bf16`` (eliminating wasted double merges), and an exact PyTorch
    fallback on CPU, non-256 ``head_dim``, or older wheels.
    """
    m, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    h_kv, s_sink = int(k_sink.shape[0]), int(k_sink.shape[1])
    k_cap = int(k_i8.shape[1]) if (k_i8 is not None and k_i8.numel() > 0) else 0
    s_tail = int(kv_len) if kv_len is not None else k_cap
    if s_tail < 0 or s_tail > k_cap:
        raise ValueError(f"kv_len={s_tail} out of range [0, {k_cap}]")
    if m == 0 or (s_sink == 0 and s_tail == 0):
        return torch.zeros_like(q)
    eff_scale = (float(d) ** -0.5) if scale is None else float(scale)

    can_cuda = (
        bool(use_kernels)
        and q.is_cuda
        and d == 256
        and q.dtype in (torch.bfloat16, torch.float16)
        and k_sink.dtype == q.dtype
        and v_sink.dtype == q.dtype
        and h_kv > 0
        and (h_q % h_kv) == 0
        and (h_q // h_kv) <= 8
        and 0 <= s_sink <= 32
    )

    if can_cuda:
        sink_merge_op = resolve_comfy_kitchen_nvrtc_op("gqa_d256_sink_merge_bf16", q.device)
        prefill_i8_op = resolve_comfy_kitchen_nvrtc_op("qsa_gqa_d256_i8_prefill", q.device)
        prefill_stage1_fn = resolve_comfy_kitchen_nvrtc_op("qsa_gqa_d256_i8_prefill_stage1", q.device)
        stage1_i8_fn = None
        choose_splits_fn = None
        try:
            import comfy_kitchen.backends.nvrtc.mt8_butterfly_gqa_kernels as _mt8_mod  # type: ignore

            stage1_i8_fn = getattr(_mt8_mod, "mt8_butterfly_gqa_d256_int8_stage1_cuda", None)
            choose_splits_fn = getattr(_mt8_mod, "choose_mt8_gqa_splits", None)
            if prefill_stage1_fn is None:
                prefill_stage1_fn = getattr(_mt8_mod, "qsa_gqa_d256_i8_prefill_stage1_cuda", None)
        except Exception:
            pass

        if sink_merge_op is not None and (
            s_tail == 0 or prefill_stage1_fn is not None or prefill_i8_op is not None or stage1_i8_fn is not None
        ):
            # Case 1: All cached tokens fit inside the BF16 sink prefix (S_tail == 0).
            if s_tail == 0:
                if m == 1 and start >= s_sink - 1:
                    out = sink_merge_op(q, k_sink, v_sink, None, None, None, scale=eff_scale)
                    if counters is not None and hasattr(counters, "gqa_sink5_merge_calls"):
                        counters.gqa_sink5_merge_calls += 1
                    return out
                return _gqa_causal_fp32_reference(q, k_sink, v_sink, start=start, scale=eff_scale)

            assert k_i8 is not None and k_sc is not None and v_i8 is not None and v_sc is not None

            def _prep_kv_args(fn: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
                if s_tail == k_cap:
                    return k_i8, k_sc, v_i8, v_sc, {}
                if _callable_accepts_kwarg(fn, "kv_len"):
                    return k_i8, k_sc, v_i8, v_sc, {"kv_len": s_tail}
                return (
                    k_i8[:, :s_tail],
                    k_sc[:, :s_tail],
                    v_i8[:, :s_tail],
                    v_sc[:, :s_tail],
                    {},
                )

            def _run_post_sink(q_sub: torch.Tensor) -> torch.Tensor:
                m_sub = int(q_sub.shape[0])
                if s_sink == 0 and m_sub > 1 and prefill_i8_op is not None:
                    ki, ksc, vi, vsc, kv_kw = _prep_kv_args(prefill_i8_op)
                    out_sub = prefill_i8_op(
                        q_sub, ki, ksc, vi, vsc, causal=True, scale=eff_scale, **kv_kw
                    )
                    if counters is not None and hasattr(counters, "gqa_i8_prefill_calls"):
                        counters.gqa_i8_prefill_calls += 1
                    return out_sub
                if m_sub > 1 and (prefill_stage1_fn is not None or prefill_i8_op is not None):
                    props = torch.cuda.get_device_properties(q_sub.device)
                    mt = 4 if m_sub <= 4 else 8
                    if choose_splits_fn is not None:
                        n_splits = choose_splits_fn(
                            s_tail,
                            props.multi_processor_count,
                            h_kv,
                            high_occ=(mt != 8),
                            m=m_sub,
                            mt=mt,
                            q_grid=(m_sub > mt),
                        )
                    else:
                        n_splits = min(8, max(1, (s_tail + 63) // 64))
                    part_o = torch.empty((m_sub, h_q, n_splits, 256), dtype=torch.float32, device=q_sub.device)
                    part_m = torch.empty((m_sub, h_q, n_splits), dtype=torch.float32, device=q_sub.device)
                    part_l = torch.empty((m_sub, h_q, n_splits), dtype=torch.float32, device=q_sub.device)
                    if prefill_stage1_fn is not None:
                        ki, ksc, vi, vsc, kv_kw = _prep_kv_args(prefill_stage1_fn)
                        part_o, part_m, part_l = prefill_stage1_fn(
                            q_sub,
                            ki,
                            ksc,
                            vi,
                            vsc,
                            causal=True,
                            n_splits=n_splits,
                            scale=eff_scale,
                            workspace=(part_o, part_m, part_l),
                            **kv_kw,
                        )
                    else:
                        assert prefill_i8_op is not None
                        ki, ksc, vi, vsc, kv_kw = _prep_kv_args(prefill_i8_op)
                        prefill_i8_op(
                            q_sub,
                            ki,
                            ksc,
                            vi,
                            vsc,
                            causal=True,
                            n_splits=n_splits,
                            scale=eff_scale,
                            workspace=(part_o, part_m, part_l),
                            **kv_kw,
                        )
                    if counters is not None and hasattr(counters, "gqa_i8_prefill_calls"):
                        counters.gqa_i8_prefill_calls += 1
                    out_sub = sink_merge_op(
                        q_sub, k_sink, v_sink, part_o, part_m, part_l, scale=eff_scale
                    )
                    if counters is not None and hasattr(counters, "gqa_sink5_merge_calls"):
                        counters.gqa_sink5_merge_calls += 1
                    return out_sub

                # Decode (m_sub == 1) or fallback when only stage1_i8_fn is available
                if stage1_i8_fn is not None:
                    ki, ksc, vi, vsc, kv_kw = _prep_kv_args(stage1_i8_fn)
                    part_o, part_m, part_l = stage1_i8_fn(
                        q_sub, ki, ksc, vi, vsc, causal=(m_sub > 1), scale=eff_scale, **kv_kw
                    )
                else:
                    assert prefill_i8_op is not None
                    props = torch.cuda.get_device_properties(q_sub.device)
                    n_splits = min(
                        max(8, (props.multi_processor_count + h_kv - 1) // h_kv),
                        max(1, (s_tail + 63) // 64),
                    )
                    part_o = torch.empty((m_sub, h_q, n_splits, 256), dtype=torch.float32, device=q_sub.device)
                    part_m = torch.empty((m_sub, h_q, n_splits), dtype=torch.float32, device=q_sub.device)
                    part_l = torch.empty((m_sub, h_q, n_splits), dtype=torch.float32, device=q_sub.device)
                    ki, ksc, vi, vsc, kv_kw = _prep_kv_args(prefill_i8_op)
                    prefill_i8_op(
                        q_sub,
                        ki,
                        ksc,
                        vi,
                        vsc,
                        causal=(m_sub > 1),
                        n_splits=n_splits,
                        scale=eff_scale,
                        workspace=(part_o, part_m, part_l),
                        **kv_kw,
                    )
                out_sub = sink_merge_op(
                    q_sub, k_sink, v_sink, part_o, part_m, part_l, scale=eff_scale
                )
                if counters is not None and hasattr(counters, "gqa_sink5_merge_calls"):
                    counters.gqa_sink5_merge_calls += 1
                return out_sub

            # Case 2: All queries are past the sink prefix (decode, speculative verify, continuation prefill).
            if start >= s_sink:
                return _run_post_sink(q)

            # Case 3: Query span straddles the sink prefix (e.g. prompt prefill from start == 0).
            n_early = min(m, s_sink - start)
            out_early = _gqa_causal_fp32_reference(
                q[:n_early], k_sink, v_sink, start=start, scale=eff_scale
            )
            if n_early >= m:
                return out_early
            out_post = _run_post_sink(q[n_early:])
            return torch.cat([out_early, out_post], dim=0)

    # Exact PyTorch fallback (CPU, non-256 head_dim, or older comfy-kitchen wheel)
    if counters is not None and hasattr(counters, "gqa_sink5_pytorch_fallback_calls"):
        counters.gqa_sink5_pytorch_fallback_calls += 1
    if s_tail > 0 and k_i8 is not None and k_sc is not None and v_i8 is not None and v_sc is not None:
        ki_act = k_i8[:, :s_tail] if s_tail < k_cap else k_i8
        ksc_act = k_sc[:, :s_tail] if s_tail < k_cap else k_sc
        vi_act = v_i8[:, :s_tail] if s_tail < k_cap else v_i8
        vsc_act = v_sc[:, :s_tail] if s_tail < k_cap else v_sc
        k_tail_deq = dequantize_kv_int8_butterfly(ki_act, ksc_act, out_dtype=torch.float32)
        v_tail_deq = dequantize_kv_int8_butterfly(vi_act, vsc_act, out_dtype=torch.float32)
        if s_sink > 0:
            k_full = torch.cat([k_sink.float(), k_tail_deq], dim=1)
            v_full = torch.cat([v_sink.float(), v_tail_deq], dim=1)
        else:
            k_full = k_tail_deq
            v_full = v_tail_deq
    else:
        k_full = k_sink.float()
        v_full = v_sink.float()
    return _gqa_causal_fp32_reference(q, k_full, v_full, start=start, scale=eff_scale)


def resolve_moe_dispatch(
    m_tokens: int,
    *,
    moe_decode_precision: str = "w4a16",
    enable_prefill_nvfp4: bool = True,
    kitchen_available: Optional[bool] = None,
    bf16_hc_mixers: bool = True,
    nvfp4_min_m: int = NVFP4_MIN_TOKENS_M,
) -> dict[str, Any]:
    """Resolve MoE kernel dispatch for ``W4A16``/``W4A8``/``W6A8`` decode and prefill-only ``NVFP4 M>=64``.

    Enforces the native ``bf16_hc_mixers=True`` invariant (hyper-connection mixers stay
    in native BF16) and routes ``m_tokens < nvfp4_min_m`` to the configured low-bit
    decode kernel (``w4a16``, ``w4a8``, ``w6a8``, ``fp8``, or ``bf16``).
    """
    if not bool(bf16_hc_mixers):
        raise ValueError(
            "Invariant violation: bf16_hc_mixers must remain True "
            "(native BF16 hyper-connection mixers cannot be quantized)."
        )
    if not isinstance(moe_decode_precision, str):
        raise ValueError(
            f"Unsupported moe_decode_precision: {moe_decode_precision!r}; "
            f"expected one of {ALLOWED_MOE_DECODE_PRECISIONS}"
        )
    dec_prec = moe_decode_precision.strip().lower()
    if dec_prec not in ALLOWED_MOE_DECODE_PRECISIONS:
        raise ValueError(
            f"Unsupported moe_decode_precision: {moe_decode_precision!r}; "
            f"expected one of {ALLOWED_MOE_DECODE_PRECISIONS}"
        )
    m = _validate_int_not_bool(m_tokens, "m_tokens", min_val=0)
    min_m = _validate_int_not_bool(nvfp4_min_m, "nvfp4_min_m", min_val=NVFP4_MIN_TOKENS_M)

    avail = detect_comfy_kitchen_nvfp4() if kitchen_available is None else bool(kitchen_available)
    if not bool(enable_prefill_nvfp4):
        return {
            "backend": f"moe_{dec_prec}_decode",
            "decode_precision": dec_prec,
            "use_nvfp4": False,
            "reason": "prefill_nvfp4_disabled",
            "m_tokens": m,
            "nvfp4_min_m": min_m,
            "kitchen_available": avail,
            "bf16_hc_mixers": True,
        }
    if not avail:
        return {
            "backend": f"moe_{dec_prec}_decode",
            "decode_precision": dec_prec,
            "use_nvfp4": False,
            "reason": "comfy_kitchen_unavailable",
            "m_tokens": m,
            "nvfp4_min_m": min_m,
            "kitchen_available": False,
            "bf16_hc_mixers": True,
        }
    if m < min_m:
        return {
            "backend": f"moe_{dec_prec}_decode",
            "decode_precision": dec_prec,
            "use_nvfp4": False,
            "reason": f"m_below_nvfp4_guard_{min_m}",
            "m_tokens": m,
            "nvfp4_min_m": min_m,
            "kitchen_available": True,
            "bf16_hc_mixers": True,
        }
    return {
        "backend": "comfy_kitchen_prefill_nvfp4",
        "decode_precision": dec_prec,
        "use_nvfp4": True,
        "reason": "ok",
        "m_tokens": m,
        "nvfp4_min_m": min_m,
        "kitchen_available": True,
        "bf16_hc_mixers": True,
    }


# ---------------------------------------------------------------------------
# 4-Block Granular CUDA-Graph Capture Scheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraphSegmentPlan:
    """Contiguous range of transformer layers captured as one CUDA-graph segment."""

    segment_idx: int
    start_layer: int
    end_layer: int  # exclusive

    @property
    def num_layers(self) -> int:
        return self.end_layer - self.start_layer


@dataclass(frozen=True)
class GraphCaptureKey:
    """Full execution signature keying captured CUDA Graphs (prevents stale replays)."""

    segment_idx: int
    device: str = "default"
    model_generation: int = 0
    storage_signature: Any = None
    shape: Any = None
    dtype: Any = None
    phase: str = "decode"
    config: Any = None


def _normalize_hashable_config(cfg: Any) -> Any:
    if cfg is None or isinstance(cfg, (bool, int, float, str, bytes)):
        return cfg
    if isinstance(cfg, torch.dtype) or isinstance(cfg, torch.device):
        return str(cfg)
    if isinstance(cfg, dict):
        return tuple(sorted((str(k), _normalize_hashable_config(v)) for k, v in cfg.items()))
    if isinstance(cfg, (list, tuple)):
        return tuple(_normalize_hashable_config(x) for x in cfg)
    if isinstance(cfg, set):
        return tuple(sorted(_normalize_hashable_config(x) for x in cfg))
    return repr(cfg)


def _infer_input_signature(
    inputs: Optional[Any],
) -> tuple[Optional[str], Optional[tuple[Any, ...]], Optional[tuple[Any, ...]], Optional[tuple[Any, ...]]]:
    """Extract a complete structural + storage + stride + offset + shape + dtype signature."""
    if inputs is None:
        return None, None, None, None
    devs: list[str] = []
    storage_entries: list[Any] = []
    shape_entries: list[Any] = []
    dtype_entries: list[Any] = []

    def _walk(obj: Any, path: tuple[Any, ...]) -> None:
        if isinstance(obj, torch.Tensor):
            devs.append(str(obj.device))
            storage_entries.append((
                path,
                int(obj.data_ptr()),
                int(obj.storage_offset()),
                tuple(int(s) for s in obj.stride()),
                int(obj.numel() * obj.element_size()),
            ))
            shape_entries.append((path, tuple(int(d) for d in obj.shape)))
            dtype_entries.append((path, str(obj.dtype)))
        elif isinstance(obj, dict):
            storage_entries.append((path, "dict", len(obj)))
            for k in sorted(obj.keys(), key=str):
                _walk(obj[k], path + (str(k),))
        elif isinstance(obj, list):
            storage_entries.append((path, "list", len(obj)))
            for idx, item in enumerate(obj):
                _walk(item, path + (idx,))
        elif isinstance(obj, tuple):
            storage_entries.append((path, "tuple", len(obj)))
            for idx, item in enumerate(obj):
                _walk(item, path + (idx,))
        else:
            storage_entries.append((path, "scalar", _normalize_hashable_config(obj)))

    _walk(inputs, ())
    if not devs and not storage_entries:
        return None, None, None, None
    dev_sig = (devs[0] if len(set(devs)) == 1 else "|".join(devs)) if devs else None
    return (
        dev_sig,
        tuple(storage_entries) if storage_entries else None,
        tuple(shape_entries) if shape_entries else None,
        tuple(dtype_entries) if dtype_entries else None,
    )


class GranularCudaGraphScheduler:
    """4-block granular CUDA-graph capture scheduler for VA-stable VMM decode.

    Partitions ``num_layers`` into contiguous segments of ``block_size`` layers
    (default ``4``) and keys every captured graph handle by
    ``(segment_idx, device, model_generation, storage_signature, shape, dtype, phase, config)``
    so batch/shape/phase/storage transitions (e.g. ``M=1 -> 8 -> 32``) never replay
    stale graphs. Offload/reload cycles bump ``model_generation`` and invalidate
    all cached handles.
    """

    def __init__(
        self,
        num_layers: int,
        *,
        block_size: int = DEFAULT_CUDA_GRAPH_BLOCK_SIZE,
        enabled: bool = True,
        max_cached_graphs: int = 64,
    ) -> None:
        self.num_layers: int = _validate_int_not_bool(num_layers, "num_layers", min_val=1)
        self.block_size: int = _validate_int_not_bool(block_size, "block_size", min_val=1)
        self.enabled: bool = bool(enabled)
        self.max_cached_graphs: int = _validate_int_not_bool(
            max_cached_graphs, "max_cached_graphs", min_val=1
        )
        segments: list[GraphSegmentPlan] = []
        seg_idx = 0
        for start in range(0, self.num_layers, self.block_size):
            end = min(self.num_layers, start + self.block_size)
            segments.append(GraphSegmentPlan(segment_idx=seg_idx, start_layer=start, end_layer=end))
            seg_idx += 1
        self.segments: tuple[GraphSegmentPlan, ...] = tuple(segments)
        self._captured: dict[GraphCaptureKey, Any] = {}
        self._model_generation: int = 0
        self.capture_count: int = 0
        self.replay_count: int = 0
        self.eager_fallback_count: int = 0
        self.invalidation_count: int = 0

    @property
    def model_generation(self) -> int:
        return self._model_generation

    def make_key(
        self,
        segment_idx: int,
        *,
        device: Optional[Any] = None,
        model_generation: Optional[int] = None,
        storage_signature: Optional[Any] = None,
        shape: Optional[Any] = None,
        dtype: Optional[Any] = None,
        phase: str = "decode",
        config: Optional[Any] = None,
        inputs: Optional[Any] = None,
    ) -> GraphCaptureKey:
        inf_dev, inf_storage, inf_shape, inf_dtype = _infer_input_signature(inputs)
        eff_dev = str(device) if device is not None else (inf_dev if inf_dev is not None else "default")
        eff_gen = (
            self._model_generation
            if model_generation is None
            else (self._model_generation, int(model_generation))
        )
        eff_storage = (
            _normalize_hashable_config(storage_signature)
            if storage_signature is not None
            else inf_storage
        )
        eff_shape = _normalize_hashable_config(shape) if shape is not None else inf_shape
        eff_dtype = _normalize_hashable_config(dtype) if dtype is not None else inf_dtype
        eff_cfg = _normalize_hashable_config(config)
        return GraphCaptureKey(
            segment_idx=int(segment_idx),
            device=eff_dev,
            model_generation=eff_gen,  # type: ignore[arg-type]
            storage_signature=eff_storage,
            shape=eff_shape,
            dtype=eff_dtype,
            phase=str(phase),
            config=eff_cfg,
        )

    def is_captured(
        self,
        segment_idx: int,
        *,
        key: Optional[GraphCaptureKey] = None,
        device: Optional[Any] = None,
        model_generation: Optional[int] = None,
        storage_signature: Optional[Any] = None,
        shape: Optional[Any] = None,
        dtype: Optional[Any] = None,
        phase: Optional[str] = None,
        config: Optional[Any] = None,
        inputs: Optional[Any] = None,
    ) -> bool:
        if key is not None:
            return key in self._captured
        if any(
            x is not None
            for x in (device, model_generation, storage_signature, shape, dtype, phase, config, inputs)
        ):
            k = self.make_key(
                segment_idx,
                device=device,
                model_generation=model_generation,
                storage_signature=storage_signature,
                shape=shape,
                dtype=dtype,
                phase="decode" if phase is None else phase,
                config=config,
                inputs=inputs,
            )
            return k in self._captured
        seg_i = int(segment_idx)
        return any(k.segment_idx == seg_i for k in self._captured)

    def invalidate(self, segment_idx: Optional[int] = None) -> int:
        """Invalidate all captured graphs for ``segment_idx`` (or all segments if ``None``)."""
        if segment_idx is None:
            n = len(self._captured)
            self._captured.clear()
            self.invalidation_count += n
            return n
        seg_i = int(segment_idx)
        keys = [k for k in self._captured if k.segment_idx == seg_i]
        for k in keys:
            self._captured.pop(k, None)
        self.invalidation_count += len(keys)
        return len(keys)

    def invalidate_on_offload(self) -> int:
        """Bump ``model_generation`` and drop all captured graphs on model offload/reload."""
        self._model_generation += 1
        return self.invalidate(None)

    on_offload_or_reload = invalidate_on_offload

    @staticmethod
    def _invoke_graph_handle(handle: Any) -> Any:
        if callable(handle):
            return handle()
        if hasattr(handle, "replay"):
            return handle.replay()
        return handle

    def run_segment(
        self,
        segment_idx: int,
        fn: Callable[[GraphSegmentPlan], Any],
        *,
        can_capture: bool = True,
        capture_fn: Optional[Callable[[GraphSegmentPlan, Callable[[GraphSegmentPlan], Any]], Any]] = None,
        device: Optional[Any] = None,
        model_generation: Optional[int] = None,
        storage_signature: Optional[Any] = None,
        shape: Optional[Any] = None,
        dtype: Optional[Any] = None,
        phase: str = "decode",
        config: Optional[Any] = None,
        inputs: Optional[Any] = None,
        refresh_inputs_fn: Optional[Callable[[], None]] = None,
    ) -> tuple[Any, str]:
        """Execute one segment, capturing per full execution signature and replaying on exact hit.

        When ``capture_fn is None``, always runs eagerly (never caching a stale
        closure over step 0). When ``capture_fn`` is provided, it must record a
        graph handle (callable or exposing ``.replay()``) keyed by the full
        ``(segment_idx, device, model_generation, storage_signature, shape, dtype, phase, config)``
        signature. If ``refresh_inputs_fn`` is provided, it is invoked prior to
        each capture/replay invocation so static input buffers stay current.
        """
        seg = self.segments[int(segment_idx)]
        if not self.enabled or not can_capture or capture_fn is None:
            self.eager_fallback_count += 1
            return fn(seg), "eager"

        key = self.make_key(
            seg.segment_idx,
            device=device,
            model_generation=model_generation,
            storage_signature=storage_signature,
            shape=shape,
            dtype=dtype,
            phase=phase,
            config=config,
            inputs=inputs,
        )

        graph_handle = self._captured.get(key)
        if graph_handle is not None:
            if refresh_inputs_fn is not None:
                refresh_inputs_fn()
            self.replay_count += 1
            return self._invoke_graph_handle(graph_handle), "replay"

        if len(self._captured) >= self.max_cached_graphs:
            oldest = next(iter(self._captured))
            self._captured.pop(oldest, None)

        if refresh_inputs_fn is not None:
            refresh_inputs_fn()
        handle = capture_fn(seg, fn)
        self._captured[key] = handle
        self.capture_count += 1
        return self._invoke_graph_handle(handle), "capture"

    def stats(self) -> dict[str, int]:
        return {
            "num_layers": self.num_layers,
            "block_size": self.block_size,
            "num_segments": len(self.segments),
            "captured_segments": len(self._captured),
            "model_generation": self._model_generation,
            "capture_count": self.capture_count,
            "replay_count": self.replay_count,
            "eager_fallback_count": self.eager_fallback_count,
            "invalidation_count": self.invalidation_count,
        }


# ---------------------------------------------------------------------------
# Frozen LlmBridgeControls
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LlmBridgeControls:
    """Immutable LLM streaming & quantization controls.

    Defaults:
      - ``lm_head_mode = "auto"`` (8-bit ``fp8_exact`` for T=0 / ``int8_exact`` for T>0)
      - ``kv_clamp_finite_fp16 = True`` (BF16 capped at ``65280.0`` + ``nan_to_num``)
      - ``moe_decode_precision = "w4a16"`` (supports ``w4a16``, ``w4a8``, ``w6a8``, ``fp8``, ``bf16``)
      - ``enable_prefill_nvfp4 = True`` with ``nvfp4_min_m = 64`` (prefill-only guard)
      - ``bf16_hc_mixers = True`` (immutable native BF16 hyper-connection invariant)
      - ``cuda_graph_block_size = 4`` (4-block granular CUDA-graph capture)
    """

    lm_head_mode: str = "auto"
    kv_cache_mode: str = KV_CACHE_MODE_BF16
    kv_clamp_finite_fp16: bool = True
    kv_clamp_max: float = FP16_FINITE_MAX
    moe_decode_precision: str = "w4a16"
    enable_prefill_nvfp4: bool = True
    nvfp4_min_m: int = NVFP4_MIN_TOKENS_M
    bf16_hc_mixers: bool = True
    cuda_graph_block_size: int = DEFAULT_CUDA_GRAPH_BLOCK_SIZE

    def __post_init__(self) -> None:
        if not bool(self.bf16_hc_mixers):
            raise ValueError(
                "Invariant violation: bf16_hc_mixers must remain True."
            )
        if (
            not isinstance(self.lm_head_mode, str)
            or self.lm_head_mode.strip().lower() not in ALLOWED_LM_HEAD_MODES
        ):
            raise ValueError(
                f"Unsupported lm_head_mode: {self.lm_head_mode!r}; expected one of {ALLOWED_LM_HEAD_MODES}"
            )
        if (
            not isinstance(self.kv_cache_mode, str)
            or self.kv_cache_mode.strip().lower() not in ALLOWED_KV_CACHE_MODES
        ):
            raise ValueError(
                f"Unsupported kv_cache_mode: {self.kv_cache_mode!r}; expected one of {ALLOWED_KV_CACHE_MODES}"
            )
        if (
            not isinstance(self.moe_decode_precision, str)
            or self.moe_decode_precision.strip().lower() not in ALLOWED_MOE_DECODE_PRECISIONS
        ):
            raise ValueError(
                f"Unsupported moe_decode_precision: {self.moe_decode_precision!r}; "
                f"expected one of {ALLOWED_MOE_DECODE_PRECISIONS}"
            )
        _validate_positive_float_not_bool(
            self.kv_clamp_max, "kv_clamp_max", max_val=FP16_FINITE_MAX
        )
        _validate_int_not_bool(
            self.nvfp4_min_m, "nvfp4_min_m", min_val=NVFP4_MIN_TOKENS_M
        )
        _validate_int_not_bool(
            self.cuda_graph_block_size, "cuda_graph_block_size", min_val=1
        )

    def resolve_lm_head(self, *, temperature: float = 0.0) -> dict[str, Any]:
        return resolve_lm_head_dispatch(
            SamplingConfig(temperature=temperature, lm_head_mode=self.lm_head_mode)
        )

    def clamp_kv(self, kv: torch.Tensor) -> torch.Tensor:
        """Apply finite-fp16 KV clamp according to this control policy."""
        return clamp_kv_finite_fp16(
            kv,
            enabled=bool(self.kv_clamp_finite_fp16),
            clamp_max=self.kv_clamp_max,
        )

    def quantize_kv(self, kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize KV tensor to INT8 group-64 using this control policy."""
        return quantize_kv_int8_group64(
            kv,
            clamp_finite_fp16=bool(self.kv_clamp_finite_fp16),
            clamp_max=self.kv_clamp_max,
        )

    def resolve_moe(
        self,
        m_tokens: int,
        *,
        kitchen_available: Optional[bool] = None,
    ) -> dict[str, Any]:
        return resolve_moe_dispatch(
            m_tokens,
            moe_decode_precision=self.moe_decode_precision,
            enable_prefill_nvfp4=self.enable_prefill_nvfp4,
            kitchen_available=kitchen_available,
            bf16_hc_mixers=self.bf16_hc_mixers,
            nvfp4_min_m=self.nvfp4_min_m,
        )

    def create_graph_scheduler(
        self,
        num_layers: int,
        *,
        enabled: bool = True,
    ) -> GranularCudaGraphScheduler:
        return GranularCudaGraphScheduler(
            num_layers=num_layers,
            block_size=self.cuda_graph_block_size,
            enabled=enabled,
        )
