"""Opt-in routing for a private UI process; no core source edits."""
import logging
import os

if os.environ.get("LTX25_IRIS_PREFETCH") == "1":
    from comfy_api.latest import io
    import nodes
    from .prefetch import PrefetchSampler

    # Built-ins are registered from file paths. A normal Python import can
    # create a second class that the UI executor never calls.
    SamplerCustomAdvanced = nodes.NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"]

    def execute(cls, noise, guider, sampler, sigmas, latent_image):
        logging.info("Experimental Iris prefetch: sampler execution started")
        return io.NodeOutput(*PrefetchSampler().run(noise, guider, sampler, sigmas, latent_image))

    SamplerCustomAdvanced.execute = classmethod(execute)
    SamplerCustomAdvanced.sample = SamplerCustomAdvanced.__dict__["execute"]
    logging.info("Experimental Iris single-weight prefetch ENABLED (standard sampler node)")

NODE_CLASS_MAPPINGS = {}
