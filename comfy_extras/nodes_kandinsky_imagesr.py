import torch
import torch.nn.functional as F

import comfy.model_base
import comfy.model_management
import comfy.utils
from comfy.ldm.kandinsky5.imagesr import BAKED_TIMESTEPS, CREATIVITY_TIMESTEPS
from comfy_api.latest import ComfyExtension, io


TILE_SIZE = 1024


def tile_starts(length, tile):
    return [*range(0, length - tile, tile * 3 // 4), length - tile]


def axis_window(window, first, last):
    weights = window.clone()
    if first:
        weights[:len(window) // 2] = 1
    if last:
        weights[len(window) // 2:] = 1
    return weights


class KandinskyImageSR(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSR",
            display_name="Kandinsky ImageSR",
            category="image/upscaling",
            description="Enhance or upscale images using the one-step Kandinsky ImageSR 2.0 model.",
            inputs=[
                io.Model.Input("model"),
                io.Vae.Input("vae", tooltip="The FLUX.1 VAE."),
                io.Image.Input("image"),
                io.Combo.Input("scale", options=["x1", "x2", "x4"], default="x4"),
                io.Int.Input("creativity", default=4, min=0, max=8),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, model, vae, image, scale, creativity) -> io.NodeOutput:
        diffusion = model.model
        if not isinstance(diffusion, comfy.model_base.KandinskyImageSR):
            raise ValueError("Kandinsky ImageSR requires an ImageSR 2.0 diffusion model.")
        if vae.latent_channels != 16 or vae.spacial_compression_encode() != 8 or vae.latent_dim != 2:
            raise ValueError("Kandinsky ImageSR requires the FLUX.1 VAE.")

        factor = int(scale[1:])
        timestep = CREATIVITY_TIMESTEPS[factor][creativity]
        index = BAKED_TIMESTEPS.index(timestep)
        tile = TILE_SIZE // factor
        device = model.load_device
        output_device = comfy.model_management.intermediate_device()
        sigma = torch.full((1,), timestep, dtype=torch.float32, device=device)

        image = image[:, :, :, :3].movedim(-1, 1)
        batch, _, height, width = image.shape
        image = F.pad(image, (0, max(0, tile - width), 0, max(0, tile - height)), mode="replicate")
        padded_h, padded_w = image.shape[-2:]
        tops, lefts = tile_starts(padded_h, tile), tile_starts(padded_w, tile)
        window = torch.hann_window(TILE_SIZE, device=output_device)
        wy = [axis_window(window, row == 0, row == len(tops) - 1) for row in range(len(tops))]
        wx = [axis_window(window, col == 0, col == len(lefts) - 1) for col in range(len(lefts))]
        progress = comfy.utils.ProgressBar(batch * len(tops) * len(lefts))
        output = torch.empty((batch, 3, height * factor, width * factor), device=output_device)
        options = model.model_options.get("transformer_options", {})

        with comfy.model_management.cuda_device_context(device):
            model.pre_run()
            try:
                for i in range(batch):
                    accum = torch.zeros((1, 3, padded_h * factor, padded_w * factor), device=output_device)
                    weights = torch.zeros((1, 1, padded_h * factor, padded_w * factor), device=output_device)
                    for row, top in enumerate(tops):
                        for col, left in enumerate(lefts):
                            comfy.model_management.throw_exception_if_processing_interrupted()
                            pixels = image[i:i + 1, :, top:top + tile, left:left + tile]
                            if factor != 1:
                                pixels = F.interpolate(pixels, size=(TILE_SIZE, TILE_SIZE), mode="bicubic", align_corners=False)
                            latent = vae.encode(pixels.clamp(0, 1).movedim(1, -1)).to(device=device, dtype=torch.float32)
                            latent = diffusion.process_latent_in(latent)
                            comfy.model_management.load_models_gpu([model], memory_required=model.memory_required(latent.shape))
                            corrected = diffusion.apply_model(latent, sigma, timestep_index=index, transformer_options=options)
                            decoded = vae.decode(diffusion.process_latent_out(corrected)).movedim(-1, 1).to(output_device)

                            y, x = top * factor, left * factor
                            blend = wy[row][:, None] * wx[col][None, :]
                            accum[:, :, y:y + TILE_SIZE, x:x + TILE_SIZE].addcmul_(decoded, blend)
                            weights[:, :, y:y + TILE_SIZE, x:x + TILE_SIZE] += blend
                            progress.update(1)
                    output[i:i + 1] = (accum / weights.clamp_min_(1e-6))[:, :, :height * factor, :width * factor]
            finally:
                model.cleanup()

        return io.NodeOutput(output.movedim(1, -1))


class KandinskyImageSRExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [KandinskyImageSR]


async def comfy_entrypoint() -> KandinskyImageSRExtension:
    return KandinskyImageSRExtension()
