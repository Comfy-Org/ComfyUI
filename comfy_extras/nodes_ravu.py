from typing_extensions import override

from comfy import ravu
from comfy_api.latest import ComfyExtension, io


class ImageUpscaleRAVU(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        template = io.MatchType.Template("input_type", [io.Image, io.Mask])
        return io.Schema(
            node_id="ImageUpscaleRAVU",
            display_name="Upscale Image/Mask (RAVU 2x)",
            category="image/upscaling",
            description="Doubles image or mask dimensions with RAVU. Masks and alpha use the luma filter independently of RGB.",
            inputs=[
                io.MatchType.Input("image", template=template, display_name="image or mask"),
                io.Int.Input("radius", default=3, min=2, max=4, tooltip="Larger radii sample more neighboring pixels and take longer."),
            ],
            outputs=[io.MatchType.Output(template=template, display_name="upscaled")],
        )

    @classmethod
    def execute(cls, image, radius) -> io.NodeOutput:
        is_mask = image.ndim == 3
        samples = image.unsqueeze(1) if is_mask else image.movedim(-1, 1)
        height, width = samples.shape[-2:]
        out = ravu.resize(samples, width * 2, height * 2, radius=radius)
        return io.NodeOutput(out.squeeze(1) if is_mask else out.movedim(1, -1))


class RAVUExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [ImageUpscaleRAVU]


async def comfy_entrypoint() -> RAVUExtension:
    return RAVUExtension()
