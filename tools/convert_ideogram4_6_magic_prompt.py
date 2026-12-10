"""Convert the Ideogram 4.6 magic prompt PEFT adapter into a ComfyUI text encoder LoRA.

    python tools/convert_ideogram4_6_magic_prompt.py <release>/magic_prompt_lora ideogram4_6_magic_prompt_lora_bf16.safetensors

The adapter targets the stock Qwen3-VL-8B (qwen3vl_8b_*.safetensors already carries the same lm_head), language model
and vision tower. Apply it to the CLIP with LoraLoader for prompt expansion only; the image conditioning uses the
CLIP without it. The PEFT scale lora_alpha / r is stored as per-module alpha keys.
"""

import argparse
import json
import logging
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIXES = {"base_model.model.model.language_model.": "text_encoders.transformer.model.", "base_model.model.model.visual.": "text_encoders.transformer.visual."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lora_dir")
    parser.add_argument("output")
    args = parser.parse_args()

    with open(os.path.join(args.lora_dir, "adapter_config.json")) as f:
        alpha = float(json.load(f)["lora_alpha"])

    out = {}
    with safe_open(os.path.join(args.lora_dir, "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            prefix = next(p for p in PREFIXES if k.startswith(p))
            name = PREFIXES[prefix] + k[len(prefix):]
            out[name] = f.get_tensor(k).to(torch.bfloat16)
            if name.endswith(".lora_A.weight"):
                out[name[:-len(".lora_A.weight")] + ".alpha"] = torch.tensor(alpha)

    logging.info("%d tensors, %.2f GiB", len(out), sum(v.nbytes for v in out.values()) / 1024**3)
    save_file(out, args.output, metadata={"format": "pt"})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
