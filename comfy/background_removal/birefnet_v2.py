# BiRefNet-V2 (https://github.com/ZhengPeng7/BiRefNet-V2, MIT), configuration of the released checkpoints.
import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy.image_encoders.dino3 import DINOv3ViTModel
from comfy.ldm.cascade.common import LayerNorm2d_op
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from comfy.ldm.modules.diffusionmodules.mmdit import Mlp

DINOV3_BASE = {"num_register_tokens": 4, "layer_norm_eps": 1e-5, "num_channels": 3, "patch_size": 16, "rope_theta": 100.0, "qkv_bias": False}

# (DINOv3 config, blocks whose outputs feed the decoder)
BACKBONE_L = (dict(DINOV3_BASE, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096), (5, 11, 17, 23))
BACKBONE_S_PLUS = (dict(DINOV3_BASE, hidden_size=384, num_hidden_layers=12, num_attention_heads=6, intermediate_size=1536, use_gated_mlp=True), (3, 5, 7, 11))

NECK_CHANNELS = [1536, 768, 384, 192]
DEC_CHANNELS = [768, 384, 192, 96]
IR_CHANNELS = 96
INTER_CHANNELS = 64


def norm2d(dim, device, dtype, operations):
    return LayerNorm2d_op(operations)(dim, eps=1e-6, device=device, dtype=dtype)


def image2patches(image, patch_size, overlap):
    if overlap == 0:
        return F.pixel_unshuffle(image, patch_size)
    B, C, H, W = image.shape
    size = patch_size + 2 * overlap
    patches = F.pad(image, (overlap,) * 4, mode="reflect").unfold(2, size, patch_size).unfold(3, size, patch_size)
    return patches.permute(0, 1, 4, 5, 2, 3).reshape(B, C * size * size, H // patch_size, W // patch_size)


class ASPPModule(nn.Module):
    def __init__(self, in_channels, planes, kernel_size, dilation, device, dtype, operations):
        super().__init__()
        self.atrous_conv = operations.Conv2d(in_channels, planes, kernel_size, padding=dilation if kernel_size > 1 else 0, dilation=dilation, bias=False, device=device, dtype=dtype)
        self.norm = norm2d(planes, device, dtype, operations)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.norm(self.atrous_conv(x)))


class ASPP(nn.Module):
    def __init__(self, channels, device, dtype, operations):
        super().__init__()
        mid = 256
        self.aspp1 = ASPPModule(channels, mid, 1, 1, device, dtype, operations)
        self.aspp2 = ASPPModule(channels, mid, 3, 6, device, dtype, operations)
        self.aspp3 = ASPPModule(channels, mid, 3, 12, device, dtype, operations)
        self.aspp4 = ASPPModule(channels, mid, 3, 18, device, dtype, operations)
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                             operations.Conv2d(channels, mid, 1, bias=False, device=device, dtype=dtype),
                                             norm2d(mid, device, dtype, operations),
                                             nn.GELU())
        self.conv1 = operations.Conv2d(mid * 5, channels, 1, bias=False, device=device, dtype=dtype)
        self.norm1 = norm2d(channels, device, dtype, operations)
        self.act = nn.GELU()

    def forward(self, x):
        pooled = self.global_avg_pool(x).expand(-1, -1, x.shape[2], x.shape[3])
        x = torch.cat((self.aspp1(x), self.aspp2(x), self.aspp3(x), self.aspp4(x), pooled), dim=1)
        return self.act(self.norm1(self.conv1(x)))


class BasicDecBlk(nn.Module):
    def __init__(self, channels, device, dtype, operations):
        super().__init__()
        self.conv_in = operations.Conv2d(channels, INTER_CHANNELS, 3, padding=1, device=device, dtype=dtype)
        self.norm_in = norm2d(INTER_CHANNELS, device, dtype, operations)
        self.act_in = nn.GELU()
        self.aspp = ASPP(INTER_CHANNELS, device, dtype, operations)
        self.conv_out = operations.Conv2d(INTER_CHANNELS, channels, 3, padding=1, device=device, dtype=dtype)
        self.norm_out = norm2d(channels, device, dtype, operations)

    def forward(self, x):
        out = self.aspp(self.act_in(self.norm_in(self.conv_in(x))))
        return self.norm_out(self.conv_out(out)) + x


class LargeKernelAttention(nn.Module):
    def __init__(self, dim, device, dtype, operations):
        super().__init__()
        self.dw = operations.Conv2d(dim, dim, 5, padding=2, groups=dim, device=device, dtype=dtype)
        self.dw_dilated = operations.Conv2d(dim, dim, 7, padding=9, groups=dim, dilation=3, device=device, dtype=dtype)
        self.pw = operations.Conv2d(dim, dim, 1, device=device, dtype=dtype)

    def forward(self, x):
        return x * self.pw(self.dw_dilated(self.dw(x)))


class LKABlock(nn.Module):
    def __init__(self, dim, device, dtype, operations):
        super().__init__()
        self.norm1 = norm2d(dim, device, dtype, operations)
        self.proj_in = operations.Conv2d(dim, dim, 1, device=device, dtype=dtype)
        self.act = nn.GELU()
        self.lka = LargeKernelAttention(dim, device, dtype, operations)
        self.proj_out = operations.Conv2d(dim, dim, 1, device=device, dtype=dtype)
        self.norm2 = operations.LayerNorm(dim, device=device, dtype=dtype)
        self.ffn = Mlp(dim, dim * 2, dtype=dtype, device=device, operations=operations)

    def forward(self, x):
        x = x + self.proj_out(self.lka(self.act(self.proj_in(self.norm1(x)))))
        return x + self.ffn(self.norm2(x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)


class DualBranchDISBlock(nn.Module):
    def __init__(self, dim, device, dtype, operations):
        super().__init__()
        self.boundary_branch = nn.Sequential(
            operations.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False, device=device, dtype=dtype),
            norm2d(dim, device, dtype, operations),
            nn.GELU(),
            operations.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False, device=device, dtype=dtype),
            norm2d(dim, device, dtype, operations),
        )
        self.context_branch = LKABlock(dim, device, dtype, operations)
        self.fusion_gate = nn.Sequential(operations.Conv2d(dim * 2, dim, 1, device=device, dtype=dtype), nn.Sigmoid())
        self.fusion_proj = operations.Conv2d(dim * 2, dim, 1, device=device, dtype=dtype)

    def forward(self, x):
        boundary = self.boundary_branch(x)
        context = self.context_branch(x)
        concat = torch.cat((boundary, context), dim=1)
        return torch.lerp(context, boundary, self.fusion_gate(concat)).add_(self.fusion_proj(concat), alpha=0.1)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, device, dtype, operations):
        super().__init__()
        self.conv_in = operations.Conv2d(in_channels, INTER_CHANNELS, 1, device=device, dtype=dtype)
        self.norm_in = norm2d(INTER_CHANNELS, device, dtype, operations)
        self.act_in = nn.GELU()
        self.dual_branch = DualBranchDISBlock(INTER_CHANNELS, device, dtype, operations)
        self.conv_out = operations.Conv2d(INTER_CHANNELS, out_channels, 3, padding=1, device=device, dtype=dtype)
        self.norm_out = norm2d(out_channels, device, dtype, operations)
        self.shortcut = nn.Sequential(operations.Conv2d(in_channels, out_channels, 1, bias=False, device=device, dtype=dtype),
                                      norm2d(out_channels, device, dtype, operations))

    def forward(self, x):
        out = self.dual_branch(self.act_in(self.norm_in(self.conv_in(x))))
        return self.norm_out(self.conv_out(out)) + self.shortcut(x)


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, device, dtype, operations):
        super().__init__()
        self.proj = operations.Conv2d(in_channels, embed_dim, 1, bias=False, device=device, dtype=dtype)
        self.norm = norm2d(embed_dim, device, dtype, operations)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.norm(self.proj(x)))


class SimpleConvs(nn.Module):
    def __init__(self, in_channels, out_channels, device, dtype, operations):
        super().__init__()
        self.compress = None
        if in_channels > INTER_CHANNELS:
            self.compress = PatchEmbedding(in_channels, INTER_CHANNELS, device, dtype, operations)
            in_channels = INTER_CHANNELS
        self.blocks = nn.Sequential(
            operations.Conv2d(in_channels, INTER_CHANNELS, 3, padding=1, bias=False, device=device, dtype=dtype),
            norm2d(INTER_CHANNELS, device, dtype, operations),
            nn.GELU(),
            operations.Conv2d(INTER_CHANNELS, out_channels, 3, padding=1, bias=False, device=device, dtype=dtype),
            norm2d(out_channels, device, dtype, operations),
            nn.GELU(),
        )

    def forward(self, x):
        if self.compress is not None:
            x = self.compress(x)
        return self.blocks(x)


class SemanticallyGuidedGateWindowAttn(nn.Module):
    def __init__(self, semantic_channels, channels, device, dtype, operations):
        super().__init__()
        self.head_dim = 16
        self.window_size = 16
        self.q_proj = nn.Sequential(operations.Conv2d(channels, channels, 1, bias=False, device=device, dtype=dtype),
                                    norm2d(channels, device, dtype, operations))
        self.kv_proj = nn.Sequential(operations.Conv2d(semantic_channels, channels * 2, 1, bias=False, device=device, dtype=dtype),
                                     norm2d(channels * 2, device, dtype, operations))
        self.out_proj = operations.Conv2d(channels, channels, 1, bias=False, device=device, dtype=dtype)
        self.gate_proj = operations.Conv2d(channels, channels, 1, device=device, dtype=dtype)
        self.comfy_attention = ComfyAttention()

    def to_windows(self, x, wh, ww):
        B, C, H, W = x.shape
        x = x.reshape(B, C // self.head_dim, self.head_dim, H // wh, wh, W // ww, ww).permute(0, 3, 5, 1, 4, 6, 2)
        return x.reshape(-1, C // self.head_dim, wh * ww, self.head_dim)

    def forward(self, x_semantic, x):
        B, C, H, W = x.shape
        ws = self.window_size
        # Maps that fit in one window attend globally; larger ones are zero padded to whole windows.
        wh, ww = (H, W) if H <= ws and W <= ws else (ws, ws)
        pad = (0, -W % ww, 0, -H % wh)
        q = self.to_windows(F.pad(self.q_proj(x), pad), wh, ww)
        k, v = self.to_windows(F.pad(self.kv_proj(x_semantic), pad), wh, ww).chunk(2, dim=1)
        heads = q.shape[1]
        out = optimized_attention_for_device(q.device)(AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v), heads,
                                                       skip_reshape=True, skip_output_reshape=True, low_precision_attention=False, preferred_attention=self.comfy_attention)
        nh, nw = (H + pad[3]) // wh, (W + pad[1]) // ww
        out = out.reshape(B, nh, nw, heads, wh, ww, self.head_dim).permute(0, 3, 6, 1, 4, 2, 5).reshape(B, C, nh * wh, nw * ww)
        return x * torch.sigmoid(self.gate_proj(self.out_proj(out[:, :, :H, :W])))


class SemanticallyGuidedGateConv(nn.Module):
    def __init__(self, channels, device, dtype, operations):
        super().__init__()
        mid = channels // 4
        self.conv_sem_align = operations.Conv2d(channels, mid, 1, bias=False, device=device, dtype=dtype)
        self.conv_det_align = operations.Conv2d(channels, mid, 1, bias=False, device=device, dtype=dtype)
        self.branch_1x1 = operations.Conv2d(mid * 2, mid, 1, bias=False, device=device, dtype=dtype)
        self.branch_3x3 = nn.Sequential(
            operations.Conv2d(mid * 2, mid * 2, 3, padding=1, groups=mid * 2, bias=False, device=device, dtype=dtype),
            operations.Conv2d(mid * 2, mid, 1, bias=False, device=device, dtype=dtype),
        )
        self.norm = norm2d(mid, device, dtype, operations)
        self.act = nn.GELU()
        self.conv_out = operations.Conv2d(mid, channels, 1, device=device, dtype=dtype)

    def forward(self, x_semantic, x):
        fused = torch.cat((self.conv_sem_align(x_semantic), self.conv_det_align(x)), dim=1)
        g = self.act(self.norm(self.branch_1x1(fused) + self.branch_3x3(fused)))
        return x * torch.sigmoid(self.conv_out(g))


class InwardReference(nn.Module):
    def __init__(self, patch_size, gate, device, dtype, operations):
        super().__init__()
        self.patch_size = patch_size
        self.overlap = int(patch_size * 0.2)
        self.ipt_blk = SimpleConvs(3 * (patch_size + 2 * self.overlap) ** 2, IR_CHANNELS, device, dtype, operations)
        self.gate = gate

    def forward(self, image, semantic):
        return self.gate(semantic, self.ipt_blk(image2patches(image, self.patch_size, self.overlap)))


class GradientStage(nn.Module):
    def __init__(self, channels, device, dtype, operations):
        super().__init__()
        hidden = 16
        self.feat = nn.Sequential(
            operations.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False, device=device, dtype=dtype),
            norm2d(channels, device, dtype, operations),
            nn.GELU(),
            operations.Conv2d(channels, hidden, 1, bias=False, device=device, dtype=dtype),
            norm2d(hidden, device, dtype, operations),
            nn.GELU(),
        )
        self.gdt_convs_attn = operations.Conv2d(hidden, channels, 1, device=device, dtype=dtype)

    def forward(self, x):
        return torch.addcmul(x, x, self.gdt_convs_attn(self.feat(x)).sigmoid())


class Decoder(nn.Module):
    def __init__(self, bb_channels, device, dtype, operations):
        super().__init__()
        self.pyramid_necks = nn.ModuleList([operations.Conv2d(bb_channels, c, 1, device=device, dtype=dtype) for c in NECK_CHANNELS])
        self.inward_refs = nn.ModuleList(
            [InwardReference(2 ** (5 - i), SemanticallyGuidedGateWindowAttn(c, IR_CHANNELS, device, dtype, operations), device, dtype, operations)
             for i, c in enumerate(NECK_CHANNELS)]
            + [InwardReference(1, SemanticallyGuidedGateConv(IR_CHANNELS, device, dtype, operations), device, dtype, operations)])
        self.decoder_blocks = nn.ModuleList([DecoderBlock(n + IR_CHANNELS, c, device, dtype, operations) for n, c in zip(NECK_CHANNELS, DEC_CHANNELS)])
        self.conv_out1 = operations.Conv2d(DEC_CHANNELS[-1] + IR_CHANNELS, 1, 1, device=device, dtype=dtype)
        self.or_module = nn.ModuleList([GradientStage(c, device, dtype, operations) for c in DEC_CHANNELS[:3]])

    def forward(self, x, features):
        prev = None
        for i, feat in enumerate(reversed(features)):
            size = (x.shape[2] >> (5 - i), x.shape[3] >> (5 - i))
            feat = self.pyramid_necks[i](F.interpolate(feat, size=size, mode="bilinear", align_corners=True))
            if prev is not None:
                feat = feat + F.interpolate(prev, size=size, mode="bilinear", align_corners=True)
            prev = self.decoder_blocks[i](torch.cat((feat, self.inward_refs[i](x, feat)), dim=1))
            if i < len(self.or_module):
                prev = self.or_module[i](prev)
        prev = F.interpolate(prev, size=x.shape[2:], mode="bilinear", align_corners=True)
        return self.conv_out1(torch.cat((prev, self.inward_refs[4](x, prev)), dim=1))


class BiRefNetV2(nn.Module):
    def __init__(self, dtype, device, operations, lite=False):
        super().__init__()
        bb_config, self.out_indices = BACKBONE_S_PLUS if lite else BACKBONE_L
        self.bb = DINOv3ViTModel(bb_config, dtype, device, operations, use_mask_token=False, use_final_norm=False)
        self.squeeze_module = BasicDecBlk(bb_config["hidden_size"], device, dtype, operations)
        self.decoder = Decoder(bb_config["hidden_size"], device, dtype, operations)

    def forward(self, pixel_values):
        x1, x2, x3, x4 = self.bb.forward_intermediates(pixel_values, self.out_indices)
        return self.decoder(pixel_values, (x1, x2, x3, self.squeeze_module(x4)))
