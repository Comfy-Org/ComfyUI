# Local patch for ComfyUI-QwenVL AILab_QwenVL.generate

Applied on MainPC so ImageBatch reference slots are not collapsed to tensor[0].
Re-apply after updating/reinstalling ComfyUI-QwenVL if multi-ref description drops extras.

In `custom_nodes/ComfyUI-QwenVL/AILab_QwenVL.py` → `generate()`, replace the single-image append with a batch loop that emits `Reference photo N:` text labels before each image.
