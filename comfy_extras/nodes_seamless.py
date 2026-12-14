import torch
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io
from nodes import MAX_RESOLUTION

# wrap-pad in latent pixels, past the VAE's receptive field so the crop is periodic
PAD = 18


def wrap_pad(x, dims, tiles, pad):
    for dim, tile in zip(dims, tiles):
        if tile:
            x = x.index_select(dim, torch.arange(-pad, x.shape[dim] + pad, device=x.device) % x.shape[dim])
    return x


def crop(x, dims, tiles, pad):
    for dim, tile in zip(dims, tiles):
        if tile:
            x = x.narrow(dim, pad, x.shape[dim] - 2 * pad)
    return x


class SeamlessTiling(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SeamlessTiling",
            display_name="Seamless Tiling",
            category="model/patch",
            description="Makes the model generate images that tile seamlessly by wrapping attention around the image edges. Supports Flux.1, Flux.3, Krea 2, Qwen Image and Qwen Image Edit, Qwen Image 2.1, Z-Image, Ideogram 4 and 4.6, MOSS-Image, MiniMax H3 (each video frame wraps) and MiniMax H3 Image. Decode with VAE Decode (Seamless), and encode tiling inputs with VAE Encode (Seamless).",
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("tile_x", default=True),
                io.Boolean.Input("tile_y", default=True),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, tile_x, tile_y) -> io.NodeOutput:
        m = model.clone()
        m.model_options["transformer_options"]["seamless_tiling"] = (tile_y, tile_x) if tile_x or tile_y else None
        return io.NodeOutput(m)


class VAEDecodeSeamless(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VAEDecodeSeamless",
            display_name="VAE Decode (Seamless)",
            category="latent",
            description="Decodes a tiling latent with its edges wrapped around, so the image tiles without a seam.",
            inputs=[
                io.Latent.Input("samples"),
                io.Vae.Input("vae"),
                io.Boolean.Input("tile_x", default=True),
                io.Boolean.Input("tile_y", default=True),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, samples, vae, tile_x, tile_y) -> io.NodeOutput:
        images = vae.decode(wrap_pad(samples["samples"], (-2, -1), (tile_y, tile_x), PAD))
        if images.ndim == 5:
            images = images.reshape(-1, *images.shape[-3:])
        return io.NodeOutput(crop(images, (1, 2), (tile_y, tile_x), PAD * vae.spacial_compression_decode()))


class VAEEncodeSeamless(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VAEEncodeSeamless",
            display_name="VAE Encode (Seamless)",
            category="latent",
            description="Encodes a tiling image with its edges wrapped around, so the latent has no border at the seam.",
            inputs=[
                io.Image.Input("pixels"),
                io.Vae.Input("vae"),
                io.Boolean.Input("tile_x", default=True),
                io.Boolean.Input("tile_y", default=True),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, pixels, vae, tile_x, tile_y) -> io.NodeOutput:
        latent = vae.encode(wrap_pad(pixels, (1, 2), (tile_y, tile_x), PAD * vae.spacial_compression_encode()))
        return io.NodeOutput({"samples": crop(latent, (-2, -1), (tile_y, tile_x), PAD)})


class ImageOffset(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageOffset",
            search_aliases=["roll", "wrap", "seamless check", "tile preview"],
            display_name="Offset Image",
            category="image/transform",
            description="Shifts the image with wrap-around and optionally repeats it in a grid, to check whether it tiles seamlessly.",
            inputs=[
                io.Image.Input("image"),
                io.DynamicCombo.Input("unit", options=[
                    io.DynamicCombo.Option("percent", [
                        io.Float.Input("offset_x", default=50.0, min=-100.0, max=100.0, step=1.0),
                        io.Float.Input("offset_y", default=50.0, min=-100.0, max=100.0, step=1.0),
                    ]),
                    io.DynamicCombo.Option("pixels", [
                        io.Int.Input("offset_x", default=0, min=-MAX_RESOLUTION, max=MAX_RESOLUTION),
                        io.Int.Input("offset_y", default=0, min=-MAX_RESOLUTION, max=MAX_RESOLUTION),
                    ]),
                ], tooltip="Offset as a percentage of the image size or in pixels."),
                io.Int.Input("repeat_x", default=1, min=1, max=16, tooltip="Number of copies stitched side by side."),
                io.Int.Input("repeat_y", default=1, min=1, max=16, tooltip="Number of copies stitched top to bottom."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, image, unit, repeat_x, repeat_y) -> io.NodeOutput:
        offset_y, offset_x = unit["offset_y"], unit["offset_x"]
        if unit["unit"] == "percent":
            offset_y, offset_x = round(offset_y * image.shape[1] / 100), round(offset_x * image.shape[2] / 100)
        image = torch.roll(image, shifts=(offset_y, offset_x), dims=(1, 2))
        return io.NodeOutput(image.repeat(1, repeat_y, repeat_x, 1))


class SeamlessExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            SeamlessTiling,
            VAEDecodeSeamless,
            VAEEncodeSeamless,
            ImageOffset,
        ]


async def comfy_entrypoint() -> SeamlessExtension:
    return SeamlessExtension()
