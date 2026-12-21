import collections
import logging
import threading
import warnings
import weakref

import comfy_kitchen as ck
import torch

import comfy_aimdo.malloc_graph
import comfy_aimdo.model_vbar
import comfy_aimdo.torch
from comfy.cli_args import args, PerformanceFeature
import comfy.memory_management
import comfy.model_management
import comfy.ops
from comfy.quant_ops import QuantizedTensor

PREFETCH_QUEUES = []


def get_prefetch_depth(transformer_options=None):
    """Blocks a prefetch queue may hold pinned at once; models opt in through transformer_options."""
    return max(1, int((transformer_options or {}).get("prefetch_depth", 1)))


def interleave_units(units, group_size):
    """Order blocks for VBAR priority so offloading takes one block from every group of group_size.

    Priority runs over slots 0, g, 2g, ... first and slots g-1, 2g-1, ... last, so the first 1/g of
    offloaded blocks land one per group instead of clustering at the tail of the model.
    """
    units = list(units)
    if group_size <= 1 or len(units) <= group_size:
        return units
    return [units[i] for r in range(group_size) for i in range(r, len(units), group_size)]


GRAPH_WARMED_MODULES = weakref.WeakSet()
GRAPH_CAPTURE_STREAMS = {}
MALLOC_GRAPHS = {}
MALLOC_GRAPH_BREAKS = 0
MALLOC_GRAPH_ROGUES = 0
MALLOC_GRAPH_USED = False
DIFFUSION_GRAPHS_WARNED = False

def _malloc_graph_break():
    global MALLOC_GRAPH_BREAKS
    MALLOC_GRAPH_BREAKS += 1
    logging.debug("Comfy model compiler graph break")

def malloc_graph_enabled(device):
    return not args.disable_comfy_compiler and comfy.memory_management.aimdo_enabled and comfy.model_management.is_device_cuda(device)

def diffusion_graphs_enabled():
    global DIFFUSION_GRAPHS_WARNED
    if PerformanceFeature.DiffusionGraphs not in args.fast:
        return False
    # Block graphs replay into inputs that are reallocated every step. Only cudaMallocAsync routes
    # those allocations through the allocation graph that keeps their addresses stable.
    try:
        backend = torch.cuda.get_allocator_backend()
    except Exception:
        backend = None
    if backend == "cudaMallocAsync":
        return True
    if not DIFFUSION_GRAPHS_WARNED:
        DIFFUSION_GRAPHS_WARNED = True
        logging.warning("--fast diffusion_graphs requires the cudaMallocAsync allocator (--cuda-malloc), disabling it.")
    return False

class _PauseMallocGraph:
    def __init__(self, sync=False):
        self.sync = sync

    def __enter__(self):
        graph = MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.pause(sync=self.sync)

    def __exit__(self, *args):
        graph = MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.resume(sync=self.sync)

def pause_malloc_graph(sync=False):
    return _PauseMallocGraph(sync)

class _MallocGraphScope:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        malloc_graph_begin(self.device)

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            malloc_graph_end()
        else:
            cleanup_malloc_graph()

def malloc_graph_scope(device):
    return _MallocGraphScope(device)

def malloc_graph_recording():
    return threading.get_ident() in MALLOC_GRAPHS

def _warmup_blas(device):
    with torch.cuda.device(device):
        torch.cuda.current_blas_handle()
        one = torch.empty((2, 2), device=device)
        torch.addmm(one[0], one, one)

def malloc_graph_begin(device):
    global MALLOC_GRAPH_USED
    if not malloc_graph_enabled(device):
        return
    thread_id = threading.get_ident()
    graph = MALLOC_GRAPHS.get(thread_id)
    if graph is None:
        # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
        _warmup_blas(device)
        capture_stream = GRAPH_CAPTURE_STREAMS.get(device)
        if capture_stream is not None:
            # CUDAGraph.reset() releases workspaces even when its stream is retained.
            with torch.cuda.stream(capture_stream):
                _warmup_blas(device)
        graph = comfy_aimdo.malloc_graph.record(
            comfy.model_management.current_stream(device), args.assert_graph_breaks
        )
        graph._comfy_cuda_graph_modules = weakref.WeakSet()
        MALLOC_GRAPHS[thread_id] = graph
    else:
        graph.push()
    if hasattr(ck, "set_allocation_context"):
        ck.set_allocation_context(pause_malloc_graph())
    graph._comfy_active = True
    MALLOC_GRAPH_USED = True

def malloc_graph_end():
    thread_id = threading.get_ident()
    graph = MALLOC_GRAPHS.get(thread_id)
    if graph is not None and graph._comfy_active:
        if graph.pop():
            _malloc_graph_break()
        graph._comfy_active = False

def cleanup_malloc_graph():
    global MALLOC_GRAPH_ROGUES

    graph = MALLOC_GRAPHS.pop(threading.get_ident(), None)
    if graph is not None:
        if graph._comfy_active:
            graph.abort()
            graph._comfy_active = False
        else:
            comfy.model_management.synchronize()
        for module in graph._comfy_cuda_graph_modules:
            _drop_graph(module)
        MALLOC_GRAPH_ROGUES += graph.rogue_count
        del graph

def start_pin_modules(comfy_modules, device, dtype=None, get_stream=None):
    registerable_size = 0
    for s in comfy_modules:
        registerable_size += comfy.memory_management.vram_aligned_size([s.weight, s.bias])
        for param_key in ("weight", "bias"):
            lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_fn is not None:
                registerable_size += lowvram_fn.memory_required()

    offload_stream, fully_faulted = comfy.ops.cast_modules_with_vbar(
        comfy_modules, None, device, None, True, return_faulted=True, get_stream=get_stream
    )
    if not (comfy_modules and comfy_modules[0]._pin_state["fast_disk"]):
        comfy.model_management.ensure_pin_registerable(registerable_size)
    ready_event = offload_stream.record_event() if offload_stream is not None else None
    return offload_stream, ready_event, fully_faulted

def finish_pin_modules(comfy_modules, device, dtype, offload_stream, ready_event, fully_faulted):
    if ready_event is not None:
        cur = comfy.model_management.current_stream(device)
        if cur is not None:
            cur.wait_event(ready_event)
        else:
            comfy.model_management.sync_stream(device, offload_stream)
    else:
        comfy.model_management.sync_stream(device, offload_stream)

    if fully_faulted and dtype is not None:
        for comfy_module in comfy_modules:
            comfy.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
    # A miss whose modules all have VBAR slots and no runtime weight functions is resolved
    # here rather than in the forward, so the block is combined and relaid out on its first
    # residency and the eager warm pass runs the kernels the graph captures on the next hit.
    elif dtype is not None and all(s._prefetch["signature"] is not None and not getattr(s, param_key + "_function", []) for s in comfy_modules for param_key in ("weight", "bias")):
        for comfy_module in comfy_modules:
            comfy.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
    else:
        return offload_stream, fully_faulted
    relayout = []
    for s in comfy_modules:
        if s._v_relayout:
            continue
        s._v_relayout = True
        group = s._combined_linear
        if group is not None and s is group.linears[0]:
            group.prepare(device)
            relayout.append(group)
        relayout.append(s)
    for s in relayout:
        if isinstance(s, (comfy.ops.MixedPrecisionOp, comfy.ops.CombinedLinear)) and isinstance(s._v_weight, QuantizedTensor) and not s._full_precision_mm:
            storage = comfy_aimdo.torch.aimdo_to_tensor(s._v, device)
            if s.comfy_gemv_optimized:
                s._v_weight = s._v_weight.optimize_for_gemv(storage)
            else:
                s._v_weight = s._v_weight.optimize_for_gemm(storage)
    return offload_stream, fully_faulted

def pin_modules(comfy_modules, device, dtype=None):
    offload_stream, ready_event, fully_faulted = start_pin_modules(comfy_modules, device, dtype)
    return finish_pin_modules(comfy_modules, device, dtype, offload_stream, ready_event, fully_faulted)

_DEFAULT_PIN_MODULES = pin_modules

def cleanup_prefetched_modules(module, comfy_modules):
    # Always drop the _prefetch marker, even if unpinning fails: a stale marker makes cast_bias_weight
    # skip the fresh cast and read the old transfer state. Clean up every module, then raise the first error.
    first_error = None
    for s in comfy_modules:
        try:
            comfy.model_management.cleanup_cast_module(s)
        except Exception as e:
            if first_error is None:
                first_error = e
    for block in getattr(module, "_v_blocks_faulted", ()):
        try:
            comfy_aimdo.model_vbar.vbar_unpin(block)
        except Exception as e:
            if first_error is None:
                first_error = e
    if hasattr(module, "_v_blocks_faulted"):
        del module._v_blocks_faulted
    if first_error is not None:
        raise first_error

def fault_graph_blocks(module, blocks):
    signatures = []
    pinned = []
    try:
        for block in blocks:
            signature = comfy_aimdo.model_vbar.vbar_fault(block)
            if signature is None:
                return None
            pinned.append(block)
            signatures.append(signature)
        module._v_blocks_faulted = pinned
        pinned = []
        return signatures
    finally:
        for block in pinned:
            comfy_aimdo.model_vbar.vbar_unpin(block)

def _drop_graph(module):
    graph = getattr(module, "_comfy_graph", None)
    if graph is None:
        return
    # reset() through the bound method surfaces the allocator's benign
    # "uncaptured free of a captured allocation" as catchable Python warnings;
    # a plain del frees from the C++ dealloc path and spams stderr instead
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph["graph"].reset()
    del module._comfy_graph

class _StreamExhaustedError(Exception):
    pass

class _PrefetchQueue:
    """Bounded lookahead prefetch queue (hard ceiling of `depth` pinned blocks)."""

    def __init__(self, items, depth, device=None):
        self.items = list(items)
        self.depth = max(1, int(depth))
        self.device = device
        self.next_idx = 0
        # Active entry: (offload_stream, (module, comfy_modules))
        self.active = None
        # Lookahead entries already faulted/pinned:
        # deque of [prefetch_item, comfy_modules, offload_stream, ready_event, fully_faulted]
        self.pinned = collections.deque()
        # Actual offload stream objects currently owned by self.active and self.pinned.
        self.live_streams = set()

def _collect_vbar_modules(prefetch):
    prefetch_modules = prefetch if isinstance(prefetch, (list, tuple)) else (prefetch,)
    comfy_modules = []
    for root in prefetch_modules:
        if root is None:
            continue
        for s in root.modules():
            if hasattr(s, "_v"):
                comfy_modules.append(s)
    return prefetch_modules, comfy_modules

def _cleanup_entry(prefetched_module, comfy_modules):
    if comfy_modules is not None:
        cleanup_prefetched_modules(prefetched_module, comfy_modules)

def cleanup_prefetch_queues():
    global PREFETCH_QUEUES
    global MALLOC_GRAPH_BREAKS
    global MALLOC_GRAPH_ROGUES
    global MALLOC_GRAPH_USED

    queues = PREFETCH_QUEUES
    # Reset before walking so a failing entry can't leave stale queues behind for every later node.
    PREFETCH_QUEUES = []
    first_error = None
    try:
        cleanup_malloc_graph()
    except Exception as e:
        first_error = e
    for queue in queues:
        if isinstance(queue, _PrefetchQueue):
            entries = []
            if queue.active is not None:
                _, (prefetched_module, comfy_modules) = queue.active
                entries.append((prefetched_module, comfy_modules))
                queue.active = None
            while queue.pinned:
                slot = queue.pinned.popleft()
                root_item = slot[0]
                root_mod = root_item[0] if isinstance(root_item, (list, tuple)) else root_item
                entries.append((root_mod, slot[1]))
            if queue.live_streams or entries:
                # Drain outstanding H2D transfers and consumer work before unpinning any entry.
                for s in list(queue.live_streams):
                    try:
                        comfy.model_management.sync_stream(queue.device, s)
                    except Exception as e:
                        if first_error is None:
                            first_error = e
                try:
                    cur = comfy.model_management.current_stream(queue.device)
                    if cur is not None and hasattr(cur, "synchronize"):
                        cur.synchronize()
                except Exception as e:
                    if first_error is None:
                        first_error = e
                queue.live_streams.clear()
            for prefetched_module, comfy_modules in entries:
                try:
                    _cleanup_entry(prefetched_module, comfy_modules)
                except Exception as e:
                    if first_error is None:
                        first_error = e
            continue

        # Only the head can have been pinned, as (offload_stream, (module, comfy_modules)). Later
        # entries, and a head that was not reached yet, still hold the raw module or module group.
        head = queue[0] if queue else None
        if not isinstance(head, tuple) or len(head) != 2 or not isinstance(head[1], tuple):
            continue
        prefetched_module, comfy_modules = head[1]
        try:
            cleanup_prefetched_modules(prefetched_module, comfy_modules)
        except Exception as e:
            # Keep unpinning the other queues; report the first failure once they are done.
            if first_error is None:
                first_error = e
    try:
        comfy.model_management.cleanup_vbar_casts()
    except Exception as e:
        if first_error is None:
            first_error = e
    GRAPH_WARMED_MODULES.clear()
    if MALLOC_GRAPH_USED:
        logging.info("Comfy model compiler graph breaks: %d, rogues: %d", MALLOC_GRAPH_BREAKS, MALLOC_GRAPH_ROGUES)
    MALLOC_GRAPH_BREAKS = 0
    MALLOC_GRAPH_ROGUES = 0
    MALLOC_GRAPH_USED = False
    if first_error is not None:
        raise first_error

def _check_cuda_graph(module, prefetch_modules, enable_graph):
    blocks = [root._v_block for root in prefetch_modules if getattr(root, "_v_block", None) is not None] if enable_graph else []
    signatures = None
    graph_hit = False
    graph = getattr(module, "_comfy_graph", None) if enable_graph else None
    if graph is not None:
        signatures = fault_graph_blocks(module, blocks)
        if signatures is not None:
            graph_hit = all(comfy_aimdo.model_vbar.vbar_signature_compare(a, b) for a, b in zip(signatures, graph["signatures"]))
    return blocks, graph, signatures, graph_hit

def _iterate_malloc_graph(malloc_graph, malloc_scope, malloc_close_scope, active):
    if malloc_graph is not None and malloc_scope is not None:
        if malloc_close_scope and active and malloc_graph.iterate(None):
            _malloc_graph_break()
        if malloc_graph.iterate(malloc_scope if active else None):
            _malloc_graph_break()

def _execute_with_graph(core, module, blocks, graph, signatures, fully_faulted, device, enable_graph, generator, malloc_graph, capture_stream):
    if core is None:
        return
    if enable_graph and fully_faulted and module in GRAPH_WARMED_MODULES:
        if signatures is None:
            signatures = fault_graph_blocks(module, blocks)
        if signatures is not None:
            _drop_graph(module)
            malloc_graph.pause()
            if graph is not None:
                with torch.cuda.stream(capture_stream):
                    _warmup_blas(device)
            graph = torch.cuda.CUDAGraph()
            if generator is not None:
                graph.register_generator_state(generator)
            malloc_graph.resume()
            # Capture-time VBAR eviction is safe after prior work completes.
            comfy.model_management.synchronize()
            capture_stream.wait_stream(comfy.model_management.current_stream(device))
            malloc_graph.pause(sync=True)
            with malloc_graph.use_stream(capture_stream):
                with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
                    malloc_graph.resume()
                    core()
                    malloc_graph.pause()
            malloc_graph.resume(sync=True)
            comfy.model_management.current_stream(device).wait_stream(capture_stream)
            graph.replay()
            module._comfy_graph = {"graph": graph, "signatures": signatures}
            malloc_graph._comfy_cuda_graph_modules.add(module)
            return
    if capture_stream is None:
        core()
    else:
        capture_stream.wait_stream(comfy.model_management.current_stream(device))
        with torch.cuda.stream(capture_stream), malloc_graph.use_stream(capture_stream):
            core()
        comfy.model_management.current_stream(device).wait_stream(capture_stream)
        GRAPH_WARMED_MODULES.add(module)

def _prime_prefetch_queue(queue, device, dtype, max_pinned):
    """Prefetch & pin up to `max_pinned` blocks into `queue.pinned` without blocking `current_stream`."""
    max_streams = max(1, comfy.model_management.NUM_STREAMS)
    while len(queue.pinned) < max_pinned and queue.next_idx < len(queue.items):
        # Never risk colliding on STREAM_AIMDO_CAST_BUFFERS when all offload streams are occupied.
        if len(queue.live_streams) >= max_streams:
            break
        item = queue.items[queue.next_idx]
        if item is None:
            queue.next_idx += 1
            continue
        root_mod = item[0] if isinstance(item, (list, tuple)) else item
        _, comfy_modules = _collect_vbar_modules(item)
        # Keep partially pinned groups reachable in queue.pinned if start_pin_modules raises.
        slot = [item, comfy_modules, None, None, False]
        queue.pinned.append(slot)
        queue.next_idx += 1

        def reserve_stream(slot=slot):
            if slot[2] is not None:
                return slot[2]
            for _ in range(max_streams):
                s = comfy.model_management.get_offload_stream(device)
                if s is None:
                    return None
                if s not in queue.live_streams:
                    # Record ownership before returning so a failure mid-copy still drains s.
                    queue.live_streams.add(s)
                    slot[2] = s
                    return s
            raise _StreamExhaustedError("all offload streams are already reserved")

        try:
            offload_stream, ready_event, fully_faulted = start_pin_modules(
                comfy_modules, device, dtype, get_stream=reserve_stream
            )
        except _StreamExhaustedError:
            queue.pinned.pop()
            queue.next_idx -= 1
            _cleanup_entry(root_mod, comfy_modules)
            break
        slot[2] = offload_stream if slot[2] is None else slot[2]
        slot[3] = ready_event
        slot[4] = fully_faulted

def _pop_bounded_queue(queue, device, module, dtype=None, core=None, enable_graph=False, generator=None, malloc_scope=None, malloc_close_scope=False, malloc_graph=None, capture_stream=None):
    # 1. Consume the previous active block now that its GPU work has been queued.
    if queue.active is not None:
        prev_stream, (prev_mod, prev_comfy_mods) = queue.active
        queue.active = None
        if prev_stream is not None:
            prev_stream.wait_stream(comfy.model_management.current_stream(device))
        try:
            _cleanup_entry(prev_mod, prev_comfy_mods)
        finally:
            if prev_stream is not None:
                queue.live_streams.discard(prev_stream)

    # 2. Tail pop (end of block loop).
    if module is None:
        first_error = None
        while queue.pinned:
            slot = queue.pinned.popleft()
            root_item = slot[0]
            root_mod = root_item[0] if isinstance(root_item, (list, tuple)) else root_item
            s = slot[2]
            synced = s is None
            try:
                if s is not None:
                    s.wait_stream(comfy.model_management.current_stream(device))
                    synced = True
                _cleanup_entry(root_mod, slot[1])
            except Exception as e:
                if first_error is None:
                    first_error = e
            finally:
                if s is not None and synced:
                    queue.live_streams.discard(s)
        _iterate_malloc_graph(malloc_graph, malloc_scope, False, False)
        if first_error is not None:
            raise first_error
        return

    # 3. Ensure the current block is at the head of `queue.pinned`, then take ownership as `queue.active`.
    if not queue.pinned:
        _prime_prefetch_queue(queue, device, dtype, 1)

    if queue.pinned:
        slot = queue.pinned.popleft()
        prefetch_item, comfy_modules, offload_stream, ready_event, fully_faulted = slot
        prefetch_modules = prefetch_item if isinstance(prefetch_item, (list, tuple)) else (prefetch_item,)
        queue.active = (offload_stream, (module, comfy_modules))
    else:
        prefetch_modules = ()
        comfy_modules = []
        offload_stream = None
        ready_event = None
        fully_faulted = False

    # 4. Check independent per-layer CUDA graph hit (when all blocks are resident).
    blocks, graph, signatures, graph_hit = _check_cuda_graph(module, prefetch_modules, enable_graph and fully_faulted)
    _iterate_malloc_graph(malloc_graph, malloc_scope, malloc_close_scope, not graph_hit)

    # 5. Prime up to `depth - 1` future blocks ahead (hard cap: 1 active + up to depth-1 pinned <= depth)
    #    BEFORE launching current block's compute so offloaded blocks stream in parallel with compute!
    _prime_prefetch_queue(queue, device, dtype, queue.depth - 1)

    if graph_hit:
        graph["graph"].replay()
        return

    # 6. Wait only on current block's H2D completion event and finish resolve/relayout.
    if comfy_modules:
        offload_stream, fully_faulted = finish_pin_modules(
            comfy_modules, device, dtype, offload_stream, ready_event, fully_faulted
        )

    # 7. Execute current block (or capture its independent per-layer CUDA graph).
    _execute_with_graph(
        core, module, blocks, graph, signatures, fully_faulted, device,
        enable_graph, generator, malloc_graph, capture_stream,
    )

def prefetch_queue_pop(queue, device, module, dtype=None, core=None, enable_graph=False, generator=None, malloc_scope=None, malloc_close_scope=False):
    malloc_graph = MALLOC_GRAPHS.get(threading.get_ident())
    if malloc_graph is not None and not malloc_graph._comfy_active:
        malloc_graph = None
    enable_graph = enable_graph and malloc_graph is not None and not args.disable_cuda_graphs and comfy.model_management.is_device_cuda(device) and getattr(module, "_v_block", None) is not None
    if queue is None:
        _iterate_malloc_graph(malloc_graph, malloc_scope, malloc_close_scope, module is not None)
        if core is not None:
            core()
        return

    capture_stream = None
    if enable_graph:
        capture_stream = GRAPH_CAPTURE_STREAMS.get(device)
        if capture_stream is None:
            capture_stream = torch.cuda.Stream(device=device)
            # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
            malloc_graph.pause()
            with torch.cuda.stream(capture_stream):
                _warmup_blas(device)
            malloc_graph.resume()
            GRAPH_CAPTURE_STREAMS[device] = capture_stream

    if isinstance(queue, _PrefetchQueue):
        _pop_bounded_queue(
            queue, device, module, dtype=dtype, core=core, enable_graph=enable_graph,
            generator=generator, malloc_scope=malloc_scope, malloc_close_scope=malloc_close_scope,
            malloc_graph=malloc_graph, capture_stream=capture_stream,
        )
        return

    prefetch = queue[1]
    prefetch_modules = prefetch if isinstance(prefetch, (list, tuple)) else (prefetch,)
    blocks, graph, signatures, graph_hit = _check_cuda_graph(module, prefetch_modules, enable_graph)
    _iterate_malloc_graph(malloc_graph, malloc_scope, malloc_close_scope, module is not None and not graph_hit)

    consumed = queue.pop(0)
    if consumed is not None:
        offload_stream, prefetch_state = consumed
        if offload_stream is not None:
            offload_stream.wait_stream(comfy.model_management.current_stream(device))
        prefetched_module, comfy_modules = prefetch_state
        if comfy_modules is not None:
            cleanup_prefetched_modules(prefetched_module, comfy_modules)

    if graph_hit:
        queue[0] = (None, (module, []))
        graph["graph"].replay()
        return

    fully_faulted = False
    if prefetch is not None:
        comfy_modules = []
        for root in prefetch_modules:
            for s in root.modules():
                if hasattr(s, "_v"):
                    comfy_modules.append(s)

        # Keep partially pinned groups reachable if pinning raises.
        queue[0] = (None, (module, comfy_modules))
        offload_stream, fully_faulted = pin_modules(comfy_modules, device, dtype)
        queue[0] = (offload_stream, (module, comfy_modules))

    _execute_with_graph(
        core, module, blocks, graph, signatures, fully_faulted, device,
        enable_graph, generator, malloc_graph, capture_stream,
    )

def make_prefetch_queue(queue, device, transformer_options):
    if (not transformer_options.get("prefetch_dynamic_vbars", False)
        or comfy.model_management.NUM_STREAMS == 0
        or comfy.model_management.is_device_cpu(device)
        or not comfy.model_management.device_supports_non_blocking(device)):
        return None

    depth = get_prefetch_depth(transformer_options)
    if depth <= 1 or pin_modules is not _DEFAULT_PIN_MODULES:
        queue = [None] + queue + [None]
        PREFETCH_QUEUES.append(queue)
        return queue

    q = _PrefetchQueue(queue, depth=depth, device=device)
    PREFETCH_QUEUES.append(q)
    return q
