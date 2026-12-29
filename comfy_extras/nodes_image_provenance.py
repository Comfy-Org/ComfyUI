import json

from comfy_api.latest import ComfyExtension, io
from comfy_extras import image_provenance


ImageProvenance = io.Custom("IMAGE_PROVENANCE")


class ImageProvenanceSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageProvenanceSettings",
            display_name="Image Provenance Settings",
            category="image/provenance",
            is_experimental=True,
            description="Connect to VAE Decode or Embed Image Provenance. All labels are public. Use at most 111 UTF-8 bytes in total. Each image gets a new content ID and UTC timestamp.",
            inputs=[
                io.String.Input("provider", default="", tooltip="Public provider name. Never enter a user ID."),
                io.String.Input("system", default="", tooltip="Generating system name."),
                io.String.Input("version", default="", tooltip="Generating system version."),
                io.String.Input("model_id", default="", tooltip="Public model label or owner/model ID."),
                io.Combo.Input("action", options=["created", "altered"]),
                io.Boolean.Input("assistive", default=False, tooltip="Is the system designed primarily as assistive technology?"),
            ],
            outputs=[ImageProvenance.Output(display_name="provenance")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # Fresh content identifiers on each execution, even when the latent is cached.
        return float("nan")

    @classmethod
    def execute(cls, provider, system, version, model_id, action, assistive):
        return io.NodeOutput(dict(provider=provider, system=system, version=version, model_id=model_id, action=action, assistive=assistive))


class EmbedImageProvenance(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="EmbedImageProvenance",
            display_name="Embed Image Provenance",
            category="image/provenance",
            is_experimental=True,
            description="Embed an unsigned disclosure in 8-bit RGB after the last edit. Requires at least 320 pixels on each side.",
            inputs=[io.Image.Input("images"), ImageProvenance.Input("provenance")],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, images, provenance):
        return io.NodeOutput(image_provenance.embed_batch(images, provenance))


class ReadImageProvenance(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ReadImageProvenance",
            display_name="Read Image Provenance",
            category="image/provenance",
            is_experimental=True,
            description="Read unsigned BP1 pixel claims as JSON. A null entry means no claim was recovered. This cannot authenticate origin.",
            inputs=[
                io.Image.Input("images"),
                io.Boolean.Input("try_recovery", default=False, tooltip="Also try sharpening and common resize ratios."),
            ],
            outputs=[io.String.Output(display_name="records_json")],
        )

    @classmethod
    def execute(cls, images, try_recovery=False):
        return io.NodeOutput(json.dumps(image_provenance.read_batch(images, try_recovery), ensure_ascii=False))


class ImageProvenanceExtension(ComfyExtension):
    async def get_node_list(self):
        return [ImageProvenanceSettings, EmbedImageProvenance, ReadImageProvenance]


async def comfy_entrypoint():
    return ImageProvenanceExtension()
