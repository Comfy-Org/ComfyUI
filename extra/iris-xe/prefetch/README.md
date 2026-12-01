# Experimental Iris Xe weight prefetch

This opt-in experiment overlaps native CPU GGUF unpacking of one next weight with
XPU work on the current layer. It learns weight order during the first prediction
of a sampler and discards all state when that sampler ends. It does not skip steps,
drop the negative branch, or reuse a previously rendered video. One future decoded
weight is retained, with an individual limit of 512 MiB. Patched LoRA tensors and
models with partial low-VRAM loading use the ordinary decoder.

This is private-process measurement tooling, not a change to core inference or
ComfyUI-GGUF source. The flag is OFF by default. The private startup plugin routes
the standard SamplerCustomAdvanced node through the experimental sampler when ON.
Keep it opt-in pending independent repetitions and broader memory/workflow tests.

## Prerequisites

Start from the working feature-xpu-iris stack described in `../README.md`, including
ComfyUI-GGUF with native Q4_K/Q6_K and mixed Q2_K/Q3_K/Q5_K/Q8_0 CPU decoders and
`libiris_unpack.so`. This experiment adds no pip packages. Tested with the existing
Python 3.10.12 / PyTorch 2.14.1+xpu environment on Iris Xe. The native decoder needs
AVX2/F16C. Do not replace a working XPU venv with the separate Wav2Lip CPU venv.

The cup graph needs these existing assets in their normal model directories:

- `diffusion_models/ltx-2.5-22b-distilled-UD-Q5_K_XL.gguf`
- `text_encoders/gemma4_12b_ltx25_uncensored-int8.safetensors`
- `vae/ltx-2.5-video-vae-conv-bf16.safetensors`

## Manual A/B with the SAME workflow

Stop the previous server. Set COMFY_PYTHON to the target machine's XPU Python.
From the ComfyUI repository:

```bash
COMFY_PYTHON=/absolute/path/to/xpu-venv/bin/python3 \
LTX25_IRIS_PREFETCH=0 bash extra/iris-xe/prefetch/run-ui.sh
```

Open `LTX25_T2V_Cup_Q5_9f_Prefetch_AB.json` from the workflow list and queue once.
Then stop the server, change only the feature flag and repeat the same workflow:

```bash
COMFY_PYTHON=/absolute/path/to/xpu-venv/bin/python3 \
LTX25_IRIS_PREFETCH=1 bash extra/iris-xe/prefetch/run-ui.sh
```

Both launches start immediately and use FP32 XPU UNet, CPU FP32 VideoVAE, native/mixed
unpack, 8 CPU threads, quad attention, disabled dynamic VRAM and LRU 5. The isolated
`ui/` directory links existing models, inputs and custom nodes. User workflows and
outputs use the original repository folders. The template is copied into
`user/default/workflows/`. Logs are under `extra/iris-xe/prefetch/logs/`.

The launcher explicitly enables `LTX25_IRIS_CPU_UNPACK=1`. By default it also
passes the homdx fork's `--intel-iris-xe` and `--cpu-vae` options. On a ComfyUI
checkout without the custom Iris CLI flag, set `COMFY_INTEL_IRIS_XE=0`; set
`COMFY_CPU_VAE=0` only if that checkout does not support CPU VAE or XPU VAE is
specifically intended. Other launch flags match the existing run-xpu setup.

The background decoder's thread count can be varied independently with
`LTX25_IRIS_PREFETCH_THREADS`. It defaults to PyTorch's current thread count.
Although this launcher sets `OMP_NUM_THREADS=8`, the latest local log reported
PyTorch's default as 4; use the logged value as the actual baseline. For example:

```bash
LTX25_IRIS_PREFETCH=1 LTX25_IRIS_PREFETCH_THREADS=20 \
bash ./run-xpu-prefetch-local.sh
```

Use 20 only on the other host with 20 logical CPUs; this measured i3 host has
only 8 logical CPUs.

Any positive integer is accepted. This controls only the native decoder running
in the prefetch worker; it does not change the main process's `OMP_NUM_THREADS`.
The log records both values. More worker threads may reduce future wait or compete
with XPU work for shared memory bandwidth. Cumulative `CPU future wait` is not
itself time saved.

### Experimental async copy path

The first implementation copies each next packed weight with `.cpu()` inside the
worker. That call can synchronize against XPU work and may reduce the intended
overlap. An opt-in staging path now queues XPU-to-host copies on a dedicated XPU
stream into pinned host memory before the current layer's matmul is submitted.
The worker waits for the copy event and decodes while the XPU runs the current
layer. Decoded pinned weights are copied back with `non_blocking=True`; their host
buffers are retained until XPU transfer events complete.

This remains experimental. Compare the previous path and the async path using
fresh server processes and the exact same cup graph. The async candidate command
is:

```bash
LTX25_IRIS_PREFETCH=1 LTX25_IRIS_PREFETCH_THREADS=4 \
LTX25_IRIS_PREFETCH_ASYNC_D2H=1 bash ./run-xpu-prefetch-local.sh
```

The log must say `async XPU-to-host staging: enabled`, and the final stage line
must report zero `async-D2H fallbacks` and zero `pinned-output fallbacks`; otherwise
that run fell back and does not measure the new path. It also reports D2H worker
wait, CPU decode time, foreground future wait, and H2D enqueue/wait time. A lower
future wait alone is not a speedup; compare the full 8-step sampler wall time.
Use 4 then 8 worker threads on this 8-logical-CPU host, leaving the main
`OMP_NUM_THREADS=8` unchanged. No XPU runtime test was possible in the development
container; the first full manual run is the runtime compatibility check.

The graph is pure T2V: white porcelain teacup on dark wooden table, original positive
AND negative prompts, Q5_K_XL, 640x384, 9 frames, 24 fps, seed 42 fixed, 8 steps,
Euler ancestral CFG++, CFG 1. No image, LoRA, audio or upscale. Keep all inputs
unchanged between sides. A repeat in the same process may return cached graph
output; that is not a prefetch benchmark.

## Measured result — 2026-11-28

Each side was a FIRST request in its own fresh ComfyUI process, including fresh
Gemma encoding of both prompts. OS file caches were not flushed. A preliminary
two-step A/B/A had bitwise identical latents. The full eight-step pair produced:

| Metric | Control | Prefetch |
|---|---:|---:|
| 8 sampling steps | 9:57 | 8:42 |
| Full request, client timer | 933.08 s | 815.81 s |
| Process peak RSS | 39.027 GiB | 41.318 GiB |
| Minimum system MemAvailable | 19.634 GiB | 18.032 GiB |

The pair reduced sampler time by about 12.6% and full-request time by about 12.6%.
Latents match bit-for-bit (max_abs=0); all 9 decoded RGB frames have the same SHA256:
`c8762b3f9b83653b56c348c55a646680e89fc28f8d8708ed636cb21fbce3fff5`.
Prefetch had 3360 hits across steps 2–8. Peak RSS increased about 2.3 GiB.

This is one full pair, not proof of a universal gain. First steps also differed
(79.43 vs 72.05 s) while prefetch was inactive on both, and GPU frequency differed.
Repeat control/candidate/control on the target PC before adopting it. Long clips,
I2V and LoRA workloads have not been validated by this cup benchmark.

## Moving to another PC

Copy this entire `extra/iris-xe/prefetch/` directory into the other working ComfyUI
checkout, or apply its format-patch commit with `git am`. Existing core files and
GGUF files are not modified by this commit. Install the prerequisites above on that
machine first; this directory alone does not supply the native decoder or models.
Set COMFY_PYTHON to that machine's existing XPU venv and use the commands above.
Do not copy a Python venv or an architecture-specific decoder binary between PCs;
rebuild the decoder from the existing `../unpack.cpp` instructions if necessary.

## UI routing correction after the first manual repeat

The initial UI startup hook patched a normally imported SamplerCustomAdvanced
class. This ComfyUI registers a separate instance of that class by loading its
file path, so the UI kept calling the original sampler. An ENABLED startup
message alone did not prove that prefetch ran. The user's initial manual pair
(control 9:16 / 14:00, supposed candidate 9:20 / 14:06) therefore showed no gain
and no `Single-weight prefetch: hits=...` line. Treat those as ordinary-path runs,
not measurements of the candidate. The separate benchmark measurements above
remain measurements of the directly invoked experimental sampler.

The hook now obtains the actual class from
`nodes.NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"]`. With flag 1, a queued sampler
must log `Experimental Iris prefetch: sampler execution started` and later
`Single-weight prefetch: hits=...` (3360 hits in the full cup benchmark). Flag 0
must retain the unmodified registered execute method.

`verify_ui_route.py` exercises real file-path registration and ComfyUI V3 class
cloning/locked-method dispatch, substituting only the costly sampler body. The
old hook fails this test (ON missed the registered class); the corrected hook
reaches prefetch exactly once, and OFF leaves the original execute method intact.
Run it with the existing XPU Python; it selects CPU and loads no model weights:

```bash
/path/to/xpu-venv/bin/python3 extra/iris-xe/prefetch/verify_ui_route.py
```

The corrected manual UI route was subsequently confirmed by the user: the log
contained the sampler execution marker and 3360 prefetch hits. Two manual
prefetch runs did not reproduce the private benchmark's speedup. The latest run
with 8 worker threads took 9:37 sampling / 14:27 total versus the user's ordinary
9:16 / 14:00. This is not a successful speed optimization on the measured host;
keep the feature OFF for routine use and use the stable launcher.

## Worker thread-count experiment — pending

An earlier 8-thread run (2026-11-28) did not improve timing: 9:37 sampling,
14:27 total, 69.359 s cumulative future wait across 3360 hits. This is foreground time waiting
for CPU decode futures, not necessarily total CPU decode time or recoverable wall
time. Read-only `top -H` sampling showed native-decoder worker threads active. The
run host reports an i3-1125G4 with 4 physical / 8 logical CPUs, so do not
oversubscribe it with 12 threads. The override remains useful for the other host.

The measured host has 4 physical / 8 logical CPUs. To test whether CPU decode
workers contend with XPU GEMM, compare 8 worker threads (A, current baseline) with
4 worker threads (B). Keep global `LTX_CPU_THREADS=8`, async D2H, model, workflow,
resolution, steps and prompts unchanged. Start a fresh server for each setting;
run twice in that server with different seeds so the second request is not a cached
graph result. Use the same idle pause between the two requests on both sides. The
server launcher has no automatic cooldown now.

```bash
LTX_CPU_THREADS=8 LTX25_IRIS_PREFETCH=1 LTX25_IRIS_PREFETCH_THREADS=8 LTX25_IRIS_PREFETCH_ASYNC_D2H=1 bash ./run-xpu-prefetch-local.sh
LTX_CPU_THREADS=8 LTX25_IRIS_PREFETCH=1 LTX25_IRIS_PREFETCH_THREADS=4 LTX25_IRIS_PREFETCH_ASYNC_D2H=1 bash ./run-xpu-prefetch-local.sh
```

Do not change global `OMP_NUM_THREADS=8` or workflow inputs. Record sampling and full request durations, first-step
duration, future wait, process RSS, available RAM and GPU frequency/utilization.
Compare repeated 4-thread runs to estimate variation. A lower wait is useful only
if sampler wall time improves without a material memory or output-quality cost.
Thread scaling is untested. On the other host, choose its logical CPU count
directly (such as 20); do not reuse the 4/8 recommendation there.

### Latest user run — 2026-12-01

With `LTX_CPU_THREADS=8`, `LTX25_IRIS_PREFETCH=1`,
`LTX25_IRIS_PREFETCH_THREADS=8`, and `LTX25_IRIS_PREFETCH_ASYNC_D2H=1`, the
user reported 8/8 sampling in 9:12 (69.07 s/step) and a full prompt time of
16:15. The log showed 3360 prefetched-weight hits, 286.472 s cumulative
foreground future wait, 318.054 s D2H worker wait, 24.732 s CPU decode,
5.788 s D2H submit, 5.620 s H2D enqueue, and zero async-D2H or pinned-output
fallbacks. This confirms the async prefetch path ran. Future-wait/stage counters
are accumulated across weights and overlap; they are not wall-clock savings.

The pasted excerpt does not identify the host, model/workflow, seed, or a paired
control run. Treat this as a successful execution record only; it does not
establish a speedup or a regression against other hosts/runs. For an A/B claim,
repeat the same workflow and seed with prefetch OFF and ON under the same host,
server-start conditions, and thread settings.
