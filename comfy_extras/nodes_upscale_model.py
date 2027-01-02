import contextlib
import itertools
import logging
from spandrel import ModelLoader, ImageModelDescriptor
from comfy import model_management
import torch
import comfy.utils
import folder_paths
from typing_extensions import override
from comfy_api.latest import ComfyExtension, io
import comfy.model_management
import comfy.model_patcher
import comfy.quant_ops
import comfy.storage
from comfy.ldm.modules.diffusionmodules.model import fused_norm_served
from comfy.patcher_extension import PatcherInjection

try:
    from spandrel_extra_arches import EXTRA_REGISTRY
    from spandrel import MAIN_REGISTRY
    MAIN_REGISTRY.add(*EXTRA_REGISTRY)
    logging.info("Successfully imported spandrel_extra_arches: support for non commercial upscale models.")
except:
    pass

class UpscaleModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UpscaleModelLoader",
            display_name="Load Upscale Model",
            category="model/loaders",
            inputs=[
                io.Combo.Input("model_name", options=folder_paths.get_filename_list("upscale_models")),
            ],
            outputs=[
                io.UpscaleModel.Output(),
            ],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        model_path = folder_paths.get_full_path_or_raise("upscale_models", model_name)
        sd = comfy.utils.load_torch_file(model_path, safe_load=True)
        if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
            sd = comfy.utils.state_dict_prefix_replace(sd, {"module.":""})
        out = ModelLoader().load_from_state_dict(sd).eval()

        if not isinstance(out, ImageModelDescriptor):
            raise Exception("Upscale model must be a single-image model.")

        out.patcher = comfy.model_patcher.CoreModelPatcher(out.model, load_device=model_management.get_torch_device(), offload_device=model_management.unet_offload_device(), fast_disk=comfy.storage.state_dict_fast_disk(sd))
        return io.NodeOutput(out)

    load_model = execute  # TODO: remove


class KitchenConv2d(torch.nn.Conv2d):
    def _conv_forward(self, input, weight, bias):
        out_size = input.shape[-2] * input.shape[-1] // (self.stride[0] * self.stride[1])
        # below this size the kitchen declines narrow convs and runs them as a conv3d, slower than conv2d
        if (input.dtype != torch.float16 or input.ndim != 4 or out_size < 128 * 128 or self.kernel_size == (1, 1) or self.groups != 1
                or self.dilation != (1, 1) or self.padding_mode != "zeros" or isinstance(self.padding, str)):
            return super()._conv_forward(input, weight, bias)

        channels_last = input.is_contiguous(memory_format=torch.channels_last) and not input.is_contiguous()
        pad_h, pad_w = self.padding
        extra = -self.out_channels % 8  # the kernel writes multiples of 8 channels
        input = torch.nn.functional.pad(input, (pad_w, pad_w, pad_h, pad_h)).contiguous(memory_format=torch.channels_last)
        if extra:  # pad copies even when there is nothing to add
            weight = torch.nn.functional.pad(weight, (0, 0, 0, 0, 0, 0, 0, extra))
            if bias is not None:
                bias = torch.nn.functional.pad(bias, (0, extra))
        out = comfy.quant_ops.ck.fp16_conv3d(input.unsqueeze(2), weight.unsqueeze(2), bias, None, (1, *self.stride)).squeeze(2)
        return out[:, :self.out_channels].contiguous(memory_format=torch.channels_last if channels_last else torch.contiguous_format)


def kitchen_conv_wanted(upscale_model, device):
    # torch's conv2d without MIOpen builds a column buffer per conv and is several times slower
    return (torch.version.hip is not None and not torch.backends.cudnn.enabled and getattr(upscale_model, "supports_half", False)
            and model_management.should_use_fp16(device) and fused_norm_served(device, torch.float16))


@contextlib.contextmanager
def fp16_kitchen_convs(loaded):
    """Run the loaded model in fp16 with its convs on comfy-kitchen, then put the original weights back. Yields a list that says per call whether fp16 overflowed."""
    model = loaded.model
    # not a clone: that shares the patch backups of the loaded patcher and would undo its patches too
    patcher = comfy.model_patcher.ModelPatcher(model, loaded.load_device, loaded.offload_device)
    for prefix, m in model.named_modules():  # each module once, even if it has several names
        for name, t in itertools.chain(m.named_parameters(prefix, recurse=False, remove_duplicate=False), m.named_buffers(prefix, recurse=False, remove_duplicate=False)):
            if t.is_floating_point():
                half = t.detach().to(torch.float16)
                patcher.add_object_patch(name, torch.nn.Parameter(half, requires_grad=False) if isinstance(t, torch.nn.Parameter) else half)
        if type(m) is torch.nn.Conv2d:
            patcher.add_object_patch(f"{prefix}.__class__".lstrip("."), KitchenConv2d)

    overflowed = []
    hooks = []

    # checked on the model itself: spandrel clamps what it returns, which turns inf into 1
    def check(module, args, output):
        output = output[0] if isinstance(output, (tuple, list)) else output
        overflowed.append(not torch.isfinite(output).all())

    patcher.set_injections("fp16_overflow", [PatcherInjection(inject=lambda p: hooks.append(p.model.register_forward_hook(check)), eject=lambda p: hooks.pop().remove())])
    try:
        patcher.patch_model(load_weights=False)
        yield overflowed
    finally:
        patcher.unpatch_model(unpatch_weights=False)


class ImageUpscaleWithModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageUpscaleWithModel",
            display_name="Upscale Image (using Model)",
            category="image/upscaling",
            search_aliases=["upscale", "upscaler", "upsc", "enlarge image", "super resolution", "hires", "superres", "increase resolution"],
            inputs=[
                io.UpscaleModel.Input("upscale_model"),
                io.Image.Input("image"),
            ],
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(cls, upscale_model, image) -> io.NodeOutput:
        device = upscale_model.patcher.load_device

        alpha = None
        if image.shape[-1] == 4:
            alpha = image[..., 3:4]
            image = image[..., :3]

        memory_required = (512 * 512 * 3) * image.element_size() * max(upscale_model.scale, 1.0) * 384.0 #The 384.0 is an estimate of how much some of these models take, TODO: make it more accurate
        memory_required += image.nelement() * image.element_size()
        model_management.load_models_gpu([upscale_model.patcher], memory_required=memory_required, force_full_load=True)

        in_img = image.movedim(-1,-3).to(device)

        overlap = 32

        output_device = comfy.model_management.intermediate_device()

        def upscale(dtype, memory_format=torch.preserve_format):
            tile = 512
            while True:
                try:
                    steps = in_img.shape[0] * comfy.utils.get_tiled_scale_steps(in_img.shape[3], in_img.shape[2], tile_x=tile, tile_y=tile, overlap=overlap)
                    pbar = comfy.utils.ProgressBar(steps)
                    return comfy.utils.tiled_scale(in_img, lambda a: upscale_model(a.to(dtype=dtype, memory_format=memory_format)), tile_x=tile, tile_y=tile, overlap=overlap, upscale_amount=upscale_model.scale, pbar=pbar, output_device=output_device)
                except Exception as e:
                    model_management.raise_non_oom(e)
                    tile //= 2
                    if tile < 128:
                        raise e

        if kitchen_conv_wanted(upscale_model, device):
            # nothing in ESRGAN depends on the memory layout
            memory_format = torch.channels_last if upscale_model.architecture.id == "ESRGAN" else torch.preserve_format
            with fp16_kitchen_convs(upscale_model.patcher) as overflowed:
                s = upscale(torch.float16, memory_format)
            if any(overflowed):
                logging.warning("The upscale model overflowed in fp16, running it again in fp32")
                del s
                s = upscale(torch.float32)
        else:
            s = upscale(torch.float32)

        s = torch.clamp(s.movedim(-3,-1), min=0, max=1.0).to(comfy.model_management.intermediate_dtype())

        if alpha is not None:
            alpha = comfy.utils.common_upscale(alpha.movedim(-1, -3).to(s), s.shape[2], s.shape[1], "bilinear", "disabled")
            s = torch.cat((s, alpha.movedim(-3, -1)), dim=-1)

        return io.NodeOutput(s)

    upscale = execute  # TODO: remove


class UpscaleModelExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            UpscaleModelLoader,
            ImageUpscaleWithModel,
        ]


async def comfy_entrypoint() -> UpscaleModelExtension:
    return UpscaleModelExtension()
