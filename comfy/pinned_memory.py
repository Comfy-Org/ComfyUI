import bisect

import comfy.model_management
import comfy.memory_management
import comfy.utils
import comfy_aimdo.host_buffer
import comfy_aimdo.torch
import torch

def flush_pin(module, module_pin):
    if module_pin.get("dirty", False):
        value = comfy.memory_management.interpret_gathered_like([module.weight], module_pin["pin"])[0]
        comfy.memory_management.write_tensor_file_slice(module.weight, value)
        module_pin["dirty"] = False

def _add_to_bucket(module, module_pin, buckets, size, priority):
    bucket = buckets.setdefault(size, [])
    entry = [-priority, 0, module]
    entry[1] = id(entry)
    bisect.insort(bucket, entry)
    module_pin["balancer_entry"] = entry

def _steal_pin(module, stack, buckets, size, priority, subset):
    if module._pin_state["writable"]:
        return False
    bucket = buckets.get(size)
    if bucket is None:
        return False

    while bucket and bucket[-1][-1] is None:
        bucket.pop()
    if not bucket:
        del buckets[size]
        return False

    if priority <= -bucket[-1][0]:
        return False

    # The victim's pin may still be the source of a queued copy, and the caller overwrites it next.
    comfy.model_management.sync_all_offload_streams()
    *_, victim = bucket.pop()
    module_pin = module._pins[subset]
    victim_pin = victim._pins[subset]
    module_pin["pin"] = victim_pin["pin"]
    module_pin["registered"] = victim_pin["registered"]
    module_pin["stack_index"] = victim_pin["stack_index"]
    stack_index = module_pin["stack_index"]
    stack[stack_index] = (module, stack[stack_index][1])

    victim_pin["registered"] = False
    del victim_pin["pin"]
    del victim_pin["stack_index"]
    del victim_pin["balancer_entry"]

    _add_to_bucket(module, module_pin, buckets, size, priority)
    return True

def get_pin(module, subset="weights"):
    pins = module.__dict__.get("_pins")
    module_pin = None if pins is None else pins.get(subset)
    pin = None if module_pin is None else module_pin.get("pin")
    if pin is None or module_pin["registered"] or comfy.model_management.DISABLE_PINNED_MEMORY:
        return pin

    _, _, stack_split, pinned_size, *_ = module._pin_state[subset]
    size = pin.nbytes
    comfy.model_management.ensure_pin_registerable(size)

    if torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1) != 0:
        comfy.model_management.discard_cuda_async_error()
        return pin

    module_pin["registered"] = True
    stack_split[0] = max(stack_split[0], module_pin["stack_index"])
    comfy.model_management.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    return pin

def create_pin_state_entry(prewarm=0, max_grow_size=0):
    hostbuf = comfy_aimdo.host_buffer.HostBuffer(0, prewarm, max_grow_size)
    hostbuf._comfy_reserved_limit = max(0, int(prewarm)) + max(0, int(max_grow_size))
    return (hostbuf, [], [-1], [0], [0], {})


def pin_memory(module, subset="weights", size=None):
    pin_state = module._pin_state
    if comfy.model_management.DISABLE_PINNED_MEMORY:
        return

    pin = get_pin(module, subset)
    if pin is not None:
        return

    pins = module.__dict__.setdefault("_pins", {})
    module_pin = pins.setdefault(subset, {})
    hostbuf, stack, stack_split, pinned_size, counter, buckets = pin_state[subset]
    if size is None:
        size = comfy.memory_management.vram_aligned_size([ module.weight, module.bias ])
    if size == 0:
        return
    registerable_size = size
    loaded = subset.endswith("-loaded")
    fast = subset.endswith("-fast")
    priority = module_pin.get("balancer_priority")

    if priority is None:
        priority = comfy.utils.bit_reverse_range(counter[0], 16)
        counter[0] += 1
        module_pin["balancer_priority"] = priority

    comfy.memory_management.extra_ram_release(comfy.memory_management.RAM_CACHE_HEADROOM)
    if (not comfy.model_management.ensure_pin_budget(size, loaded=loaded) or
        not comfy.model_management.ensure_pin_registerable(registerable_size, evict_active=not fast)):
        return _steal_pin(module, stack, buckets, size, priority, subset)

    offset = hostbuf.size
    reserved_limit = getattr(hostbuf, "_comfy_reserved_limit", None)
    if reserved_limit is not None and offset + size > reserved_limit:
        return _steal_pin(module, stack, buckets, size, priority, subset)

    extended = False
    try:
        hostbuf.extend(size=size, register=False)
        extended = True
        pin = comfy_aimdo.torch.hostbuf_to_tensor(hostbuf)[offset:offset + size]
        pin.untyped_storage()._comfy_hostbuf = hostbuf
        if torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1) != 0:
            comfy.model_management.discard_cuda_async_error()
            comfy.model_management.free_registrations(size, evict_active=not fast)
            if torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1) != 0:
                comfy.model_management.discard_cuda_async_error()
                del pin
                hostbuf.truncate(offset, do_unregister=False)
                return _steal_pin(module, stack, buckets, size, priority, subset)
    except RuntimeError:
        if extended:
            hostbuf.truncate(offset, do_unregister=False)
        else:
            cap = max(0, offset + size - 1)
            hostbuf._comfy_reserved_limit = (
                cap if reserved_limit is None else min(reserved_limit, cap)
            )
        return _steal_pin(module, stack, buckets, size, priority, subset)

    module_pin["pin"] = pin
    if pin_state["writable"]:
        module._pin_subset = subset
    stack.append((module, offset))
    module_pin["registered"] = True
    module_pin["stack_index"] = len(stack) - 1
    stack_split[0] = max(stack_split[0], module_pin["stack_index"])
    comfy.model_management.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    _add_to_bucket(module, module_pin, buckets, size, priority)
    return True
