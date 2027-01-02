"""Exercise the real V3 node execution route without loading a large model."""
import asyncio
import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
APP = HERE.parents[2]
sys.path.insert(0, str(APP))
sys.argv = [sys.argv[0], "--cpu"]

import comfy.options
comfy.options.enable_args_parsing()
import nodes
from execution import _async_map_node_over_list


async def main():
    assert await nodes.load_custom_node(
        str(APP / "comfy_extras/nodes_custom_sampler.py"), module_parent="comfy_extras")
    registered = nodes.NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"]
    original = registered.execute.__func__

    def load(flag):
        os.environ["LTX25_IRIS_PREFETCH"] = flag
        name = "iris_prefetch_route_check_" + flag
        spec = importlib.util.spec_from_file_location(
            name, HERE / "ui_plugin.py", submodule_search_locations=[str(HERE)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("0")
    assert registered.execute.__func__ is original, "OFF modified the registered node"
    print("PASS: OFF preserves the registered execute method", flush=True)
    enabled = load("1")
    assert registered.execute.__func__ is not original, "ON missed the registered class"
    calls = []
    marker = {"samples": "prefetch-route-marker"}

    def fake_run(self, noise, guider, sampler, sigmas, latent_image):
        calls.append(latent_image)
        return marker, marker

    # Use ComfyUI's real class-cloning and locked-method dispatch. Only the
    # expensive sampler body is substituted, so this catches wrong-class hooks.
    with patch.object(enabled.PrefetchSampler, "run", fake_run):
        output = await _async_map_node_over_list(
            "route-check", "11", registered,
            {k: [marker] for k in ("noise", "guider", "sampler", "sigmas", "latent_image")},
            registered.FUNCTION)
    assert len(calls) == 1 and output[0].result == (marker, marker)
    print("PASS: ON reached prefetch exactly once through real V3 execution", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
