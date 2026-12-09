from .utils import load_torch_file
import torch
import logging

import comfy.ops
import comfy.model_patcher
import comfy.model_management
import comfy.storage
import comfy.clip_model
import comfy.background_removal.birefnet
import comfy.background_removal.birefnet_v2


class BackgroundRemovalModel():
    def __init__(self, model_class, working_dtypes, fast_disk=False, **kwargs):
        self.load_device = comfy.model_management.text_encoder_device()
        offload_device = comfy.model_management.text_encoder_offload_device()
        self.dtype = torch.bfloat16 if torch.bfloat16 in working_dtypes and comfy.model_management.should_use_bf16(self.load_device) else torch.float32
        self.model = model_class(dtype=self.dtype, device=offload_device, operations=comfy.ops.manual_cast, **kwargs)
        self.model.eval()

        self.patcher = comfy.model_patcher.CoreModelPatcher(self.model, load_device=self.load_device, offload_device=offload_device, fast_disk=fast_disk)

    def load_sd(self, sd):
        return self.model.load_state_dict(sd, strict=False, assign=self.patcher.is_dynamic())

    def get_sd(self):
        return self.model.state_dict()

    def encode_image(self, image, image_size=None):
        comfy.model_management.load_model_gpu(self.patcher)
        H, W = image.shape[1], image.shape[2]
        pixel_values = comfy.clip_model.clip_preprocess(image.to(device=self.load_device, dtype=torch.float32), size=image_size or 1024, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], crop=False).to(self.dtype)

        out = torch.cat([self.model(pixel_values=pixel_values[i:i + 1]) for i in range(pixel_values.shape[0])], dim=0).float()
        out = torch.nn.functional.interpolate(out, size=(H, W), mode="bicubic", antialias=False)

        mask = out.sigmoid().to(device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())
        return mask.squeeze(1)  # (B, 1, H, W) -> (B, H, W)


def load_background_removal_model(sd):
    fast_disk = comfy.storage.state_dict_fast_disk(sd)
    if "bb.layers.1.blocks.0.attn.relative_position_index" in sd:
        bg_model = BackgroundRemovalModel(comfy.background_removal.birefnet.BiRefNet, [torch.float32], fast_disk=fast_disk)
    elif "decoder.pyramid_necks.0.weight" in sd:
        bg_model = BackgroundRemovalModel(comfy.background_removal.birefnet_v2.BiRefNetV2, [torch.bfloat16, torch.float32], fast_disk=fast_disk, lite="bb.layer.0.mlp.gate_proj.weight" in sd)
    else:
        return None

    m, u = bg_model.load_sd(sd)
    if len(m) > 0:
        logging.warning("missing background removal: {}".format(m))
    u = set(u)
    keys = list(sd.keys())
    for k in keys:
        if k not in u:
            sd.pop(k)
    return bg_model

def load(ckpt_path):
    sd = load_torch_file(ckpt_path)
    return load_background_removal_model(sd)
