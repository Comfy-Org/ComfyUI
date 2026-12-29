"""MiniMax H3 text/vision conditioning: Qwen3-VL-32B (truncated to 50 layers).

The H3 presentation is NOT chat-templated: token ids are raw prompt/label text
(no special tokens) with explicit vision blocks spliced in:

  t2va:   <prompt>
  fl2va:  "<Picture 1>: " <vision block> ["<Picture 2>: " <vision block>] <prompt>
  image:  "Picture 1: " <vision block> ["Picture 2: " <vision block> ...] <prompt>  (MiniMax-H3-Image edits)
  ref2va: per condition in request order (1-based ordinals per type):
            image -> "<Picture i>: " <vision block>
            audio -> "<Audio j>: "              (audio never enters Qwen)
            video -> "<Video k>: " then per 2-frame temporal block
                     "<T.T seconds>" <vision block(2 frames)>
          then <prompt>

The conditioning is the unnormalized hidden state after LM layer 50 (the
converted checkpoint is truncated there, so this is simply the last-layer
output with no final norm). Vision-pad positions carry adaLN token tag 0
(video modality) in the DiT; text positions carry tag 1 — the tags are
returned alongside the embeddings as "minimax_token_tags".
"""

import torch
import torch.nn.functional as F
import comfy.model_management
import comfy.ops
import comfy.sd1_clip
import comfy_kitchen
from .llama import rope_matrix
from .qwen3vl import Qwen3VL, Qwen3VLSDTokenizer
from .qwen_vl import smart_resize

VISION_START = 151652
VISION_END = 151653
# FL2VA/Ref2VA tokenizer_config extends Qwen with these, ids fixed by the released tokenizer
MINIMAX_EXTRA_TOKENS = {"<d>": 151669, "</d>": 151670, "<|cutoff|>": 151671,
                        "<|lyrics_start|>": 151672, "<|lyrics_end|>": 151673,
                        "<|caption_start|>": 151674, "<|caption_end|>": 151675}
QWEN_IMAGE_MEAN = [0.5, 0.5, 0.5]
QWEN_IMAGE_STD = [0.5, 0.5, 0.5]
# p-h3-image: Qwen3-VL-4B hidden states read by the text connector, the last one normed
PH3_IMAGE_HIDDEN_STATES = [13, 19, 25, 31, 36]
PH3_IMAGE_TEXT_DIM = 5120
# ref2va: the layer whose attention from the prompt to the references is returned as their importance (PCRG)
IMPORTANCE_LAYER = 40


def process_video_block(frames, patch_size=16, temporal_patch_size=2, merge_size=2,
                        min_pixels=3136, max_pixels=12845056):
    """[2, H, W, C] frame pair -> (flatten_patches, grid_thw) with grid_t=1.

    Same resize/normalize policy as process_qwen2vl_images, but the two frames
    fill the temporal patch instead of repeating a single frame.
    """
    t, height, width, _ = frames.shape
    imgs = frames.permute(0, 3, 1, 2)
    h_bar, w_bar = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels)

    imgs = F.interpolate(imgs, size=(h_bar, w_bar), mode="bilinear", align_corners=False)
    mean = torch.tensor(QWEN_IMAGE_MEAN, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(QWEN_IMAGE_STD, device=imgs.device).view(1, 3, 1, 1)
    imgs = (imgs - mean) / std

    grid_h = h_bar // patch_size
    grid_w = w_bar // patch_size
    patches = imgs.reshape(1, temporal_patch_size, 3, grid_h // merge_size, merge_size,
                           patch_size, grid_w // merge_size, merge_size, patch_size)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flatten = patches.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    grid_thw = torch.stack([torch.tensor([1, grid_h, grid_w], device=frames.device, dtype=torch.long)])
    return flatten, grid_thw


def token_tags_from_embeds_info(seq_len, embeds_info):
    # whole vision block VIDEO(0), including the flanking <|vision_start|>/<|vision_end|> tokens
    # embeds_info spans cover only the expanded embeddings, so widen by one on each side.
    tags = torch.ones(seq_len, dtype=torch.long)
    for e in embeds_info:
        if e.get("type") == "image":
            tags[max(0, e["index"] - 1):e["index"] + e["size"] + 1] = 0
    return tags


class MiniMaxQwen3VL(Qwen3VL):
    model_type = "qwen3vl_32b"

    def preprocess_embed(self, embed, device):
        if embed["type"] == "image" and embed.get("minimax_video_block", False):
            flatten, grid = process_video_block(embed["data"])
            merged, deepstack = self.visual(flatten.to(device, dtype=torch.float32), grid)
            extra = {"grid": grid, "deepstack": deepstack}
        else:
            merged, extra = super().preprocess_embed(embed, device)
        if "minimax_ref" in embed:
            extra["ref"] = embed["minimax_ref"]
        return merged, extra

    def forward(self, input_ids, attention_mask=None, embeds=None, num_tokens=None,
                intermediate_output=None, final_layer_norm_intermediate=True,
                dtype=None, embeds_info=[], **kwargs):
        seq = embeds.shape[1] if embeds is not None else input_ids.shape[1]
        self.last_token_tags = token_tags_from_embeds_info(seq, embeds_info)
        self.last_ref_importance = None
        refs = [e for e in embeds_info if "ref" in (e.get("extra") or {})]
        if not refs or intermediate_output is not None:
            return super().forward(input_ids, attention_mask=attention_mask, embeds=embeds,
                                   num_tokens=num_tokens, intermediate_output=intermediate_output,
                                   final_layer_norm_intermediate=final_layer_norm_intermediate,
                                   dtype=dtype, embeds_info=embeds_info, **kwargs)
        position_ids, visual_pos_masks, deepstack = self.build_image_inputs(embeds, embeds_info)
        x, hidden = super().forward(input_ids, attention_mask=attention_mask, embeds=embeds, num_tokens=num_tokens,
                                    intermediate_output=[IMPORTANCE_LAYER], final_layer_norm_intermediate=False,
                                    dtype=dtype, embeds_info=embeds_info, position_ids=position_ids,
                                    visual_pos_masks=visual_pos_masks, deepstack_embeds=deepstack, **kwargs)
        self.last_ref_importance = self.reference_importance(hidden[:, 0], position_ids, refs)
        return x, None

    def reference_importance(self, hidden, position_ids, refs):
        """PCRG importance of each reference's vision tokens: the attention the prompt places on them at
        IMPORTANCE_LAYER (summed over the prompt rows under the causal mask and over the heads, averaged over a
        video's 2-frame blocks), clipped to its 1st-99th percentile and scaled to [0, 1]. hidden is that layer's
        input. Returns one [rows, columns] map on the Qwen token grid per reference."""
        seq = hidden.shape[1]
        start = max(e["index"] + e["size"] for e in refs)  # the prompt follows the last reference
        layer = self.model.layers[IMPORTANCE_LAYER]
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        q = attn.q_norm(attn.q_proj(x[:, start:]).view(1, seq - start, attn.num_heads, attn.head_dim).transpose(1, 2))
        k = attn.k_norm(attn.k_proj(x).view(1, seq, attn.num_kv_heads, attn.head_dim).transpose(1, 2))
        rope = rope_matrix(self.model.compute_freqs_cis(position_ids, x.device)).unsqueeze(0)  # [1, 1, seq, head_dim / 2, 2, 2]
        q = comfy_kitchen.apply_rope_split_half1(q, rope[:, :, start:])[0].float()
        k = comfy_kitchen.apply_rope_split_half1(k, rope)[0].float()
        future = torch.ones(seq - start, seq - start, dtype=torch.bool, device=x.device).triu_(1)
        mass = torch.zeros(seq, device=x.device)
        for head in range(attn.num_heads):
            scores = q[head] @ k[head * attn.num_kv_heads // attn.num_heads].T * attn.head_dim ** -0.5
            scores[:, start:].masked_fill_(future, float("-inf"))
            mass += scores.softmax(dim=-1).sum(dim=0)
        blocks = {}
        for e in refs:
            _, h, w = e["extra"]["grid"][0].tolist()
            blocks.setdefault(e["extra"]["ref"], []).append(mass[e["index"]:e["index"] + e["size"]].view(h // 2, w // 2))
        maps = []
        for ref in sorted(blocks):
            m = torch.stack(blocks[ref]).mean(dim=0)
            low, high = torch.quantile(m.flatten(), torch.tensor([0.01, 0.99], device=m.device))
            maps.append(((m.clamp(low, high) - low) / (high - low + 1e-9)).to(comfy.model_management.intermediate_device()))
        return maps


class TextConnector(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dtype=None, device=None, operations=None):
        super().__init__()
        self.input_mean = torch.nn.Parameter(torch.empty(in_channels, dtype=dtype, device=device))
        self.input_std = torch.nn.Parameter(torch.empty(in_channels, dtype=dtype, device=device))
        self.proj = operations.Linear(in_channels, out_channels, bias=False, dtype=dtype, device=device)
        self.output_mean = torch.nn.Parameter(torch.empty(out_channels, dtype=dtype, device=device))
        self.output_std = torch.nn.Parameter(torch.empty(out_channels, dtype=dtype, device=device))
        self.sink_embedding = torch.nn.Parameter(torch.empty(out_channels, dtype=dtype, device=device))

    def forward(self, hidden_states):
        # [B, layers, T, C] -> [B, T, layers * C] standardized, projected and rescaled; the first token is replaced by the sink
        x = hidden_states.movedim(1, 2).flatten(2)
        x = (x - comfy.ops.cast_to_input(self.input_mean, x)) / comfy.ops.cast_to_input(self.input_std, x)
        x = self.proj(x)
        x = torch.addcmul(comfy.ops.cast_to_input(self.output_mean, x), x, comfy.ops.cast_to_input(self.output_std, x))
        sink = comfy.ops.cast_to_input(self.sink_embedding, x).expand(x.shape[0], 1, -1)
        return torch.cat([sink, x[:, 1:]], dim=1)


class PH3ImageQwen3VL(MiniMaxQwen3VL):
    model_type = "qwen3vl_4b"

    def __init__(self, config_dict, dtype, device, operations):
        super().__init__(config_dict, dtype, device, operations)
        # float32 and never quantized: the mixed-precision ops of a quantized file would load it at the compute dtype
        self.text_connector = TextConnector(len(PH3_IMAGE_HIDDEN_STATES) * self.model.config.hidden_size, PH3_IMAGE_TEXT_DIM,
                                            dtype=torch.float32, device=device, operations=comfy.ops.manual_cast)

    def forward(self, *args, **kwargs):
        x, hidden_states = super().forward(*args, **kwargs)
        hidden_states[:, -1] = x  # The P-H3 connector expects the normalized final layer.
        return x, self.text_connector(hidden_states)


class MiniMaxH3ClipModel(comfy.sd1_clip.SDClipModel):
    def __init__(self, device="cpu", layer="last", layer_idx=None, dtype=None, model_class=MiniMaxQwen3VL, model_options={}):
        super().__init__(device=device, layer=layer, layer_idx=None, textmodel_json_config={},
                         dtype=dtype, special_tokens={"pad": 151643}, layer_norm_hidden_state=False,
                         model_class=model_class, enable_attention_masks=False,
                         return_attention_masks=False, model_options=model_options)

    def encode_token_weights(self, token_weight_pairs):
        out = super().encode_token_weights(token_weight_pairs)
        tags = getattr(self.transformer, "last_token_tags", None)
        if tags is not None:
            extra = out[2] if len(out) > 2 and isinstance(out[2], dict) else {}
            extra["minimax_token_tags"] = tags
            importance = getattr(self.transformer, "last_ref_importance", None)
            if importance is not None:
                extra["minimax_ref_importance"] = importance
            out = (out[0], out[1], extra)
        return out


class PH3ImageClipModel(MiniMaxH3ClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__(device=device, layer=PH3_IMAGE_HIDDEN_STATES, dtype=dtype, model_class=PH3ImageQwen3VL, model_options=model_options)


class MiniMaxH3TEModel(comfy.sd1_clip.SD1ClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__(device=device, dtype=dtype, name="qwen3vl_32b",
                         clip_model=MiniMaxH3ClipModel, model_options=model_options)


class PH3ImageTEModel(comfy.sd1_clip.SD1ClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__(device=device, dtype=dtype, name="qwen3vl_4b",
                         clip_model=PH3ImageClipModel, model_options=model_options)


class MiniMaxQwenSDTokenizer(Qwen3VLSDTokenizer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer.add_special_tokens({"additional_special_tokens": list(MINIMAX_EXTRA_TOKENS)})
        self.inv_vocab = {v: k for k, v in self.tokenizer.get_vocab().items()}


class MiniMaxH3Tokenizer(comfy.sd1_clip.SD1Tokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        tokenizer = lambda *a, **kw: MiniMaxQwenSDTokenizer(*a, **kw, embedding_size=5120, embedding_key="qwen3vl_32b")
        super().__init__(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data, name="qwen3vl_32b", tokenizer=tokenizer)

    @staticmethod
    def _vision_entry(data, video_block=False, ref=None):
        emb = {"type": "image", "data": data, "original_type": "image"}
        if video_block:
            emb["minimax_video_block"] = True
        if ref is not None:
            emb["minimax_ref"] = ref
        return emb

    def tokenize_with_weights(self, text, return_word_ids=False, images=[],
                              minimax_ref_items=None, picture_label="<Picture %d>: ", **kwargs):
        entries = []

        def add_text(s):
            if not s:
                return
            token_batches = getattr(self, self.clip).tokenize_with_weights(
                s,
                return_word_ids=False,
                disable_weights=True,
            )
            if len(token_batches) != 1:
                raise ValueError("MiniMax H3 text segment exceeds the supported prompt length.")
            entries.extend(token_batches[0])

        def add_vision(data, video_block=False, ref=None):
            entries.append((VISION_START, 1.0))
            entries.append((self._vision_entry(data, video_block, ref), 1.0))
            entries.append((VISION_END, 1.0))

        if minimax_ref_items:
            counters = {"image": 0, "audio": 0, "video": 0}
            for item in minimax_ref_items:
                kind = item["type"]
                counters[kind] += 1
                ref = counters["image"] + counters["video"] - 1  # visual references in request order, as the DiT packs them
                if kind == "image":
                    add_text("<Picture %d>: " % counters["image"])
                    add_vision(item["data"], ref=ref)
                elif kind == "audio":
                    add_text("<Audio %d>: " % counters["audio"])
                elif kind == "video":
                    frames = item["data"]  # [T, H, W, C], sampled at 2 fps
                    timestamps = item.get("timestamps")
                    if timestamps is None:
                        timestamps = [i / 2.0 for i in range(frames.shape[0])]
                    if frames.shape[0] % 2 == 1:  # repeat-pad to temporal patch of 2
                        frames = torch.cat([frames, frames[-1:]], dim=0)
                        timestamps = list(timestamps) + [timestamps[-1]]
                    add_text("<Video %d>: " % counters["video"])
                    for i in range(0, frames.shape[0], 2):
                        block_ts = (timestamps[i] + timestamps[i + 1]) / 2.0
                        add_text("<%.1f seconds>" % block_ts)
                        add_vision(frames[i:i + 2], video_block=True, ref=ref)
        else:
            for i, img in enumerate(images):
                add_text(picture_label % (i + 1))
                add_vision(img)

        add_text(text)
        if len(entries) == 0:
            entries.append((151643, 1.0))
        if return_word_ids:
            entries = [t + (0,) for t in entries]
        return {self.clip: [entries]}


class PH3ImageTokenizer(MiniMaxH3Tokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        tokenizer = lambda *a, **kw: Qwen3VLSDTokenizer(*a, **kw, embedding_size=2560, embedding_key="qwen3vl_4b")
        comfy.sd1_clip.SD1Tokenizer.__init__(self, embedding_directory=embedding_directory, tokenizer_data=tokenizer_data, name="qwen3vl_4b", tokenizer=tokenizer)


def te(dtype_llama=None, llama_quantization_metadata=None, te_model=MiniMaxH3TEModel, **kwargs):
    class MiniMaxH3TEModel_(te_model):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            if dtype_llama is not None:
                dtype = dtype_llama
            if llama_quantization_metadata is not None:
                model_options = model_options.copy()
                model_options["quantization_metadata"] = llama_quantization_metadata
            super().__init__(device=device, dtype=dtype, model_options=model_options)
    return MiniMaxH3TEModel_
