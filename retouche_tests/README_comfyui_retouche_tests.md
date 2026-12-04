# ComfyUI retouche test bench (subject crop, close cut, background removal)

## Scope
This bench provides reproducible ComfyUI workflows and helper scripts for:
- background-removal benchmarking
- prompt-guided close cuts
- subject crop from mask
- EPS rasterization pre-step
- CMYK export post-step

## Environment discovery (this workspace)
- ComfyUI root: `/home/paperspace/Documents/ComfyUI`
- Custom nodes root: `/home/paperspace/Documents/ComfyUI/custom_nodes`
- `uv` version: `0.6.5`
- `uv run python` interpreter: `/home/paperspace/Documents/ComfyUI/.venv/bin/python3` (Python `3.11.11`)
- Plain `python` interpreter: `/usr/local/bin/python` (Python `3.9.23`)

Important:
- Use `uv run python ...` and `uv pip install ...` to stay on ComfyUI's `.venv`.
- Plain `python` points to a different interpreter and should not be used for ComfyUI node deps.
- `uv` cache was read-only at `$HOME/.cache/uv`; this was handled with `UV_CACHE_DIR=/tmp/uv-cache`.

## Installed custom nodes
Installed under `custom_nodes/`:
- `ComfyUI-RMBG`
- `comfyui_segment_anything`
- `ComfyUI_essentials`
- `ComfyUI-KJNodes`
- `comfyui_remove_background` (optional baseline)
- `ComfyUI-YCYY-InSPyReNet`

Dependency installation was run via `uv pip install -r requirements.txt` in each node directory.

## Startup verification
Timed startup check was run with:
- `UV_CACHE_DIR=/tmp/uv-cache uv run python main.py --cpu --listen 127.0.0.1 --port 8199` (timeout-wrapped)

Observed:
- New custom nodes imported successfully (`ComfyUI-RMBG`, `comfyui_segment_anything`, `ComfyUI_essentials`, `ComfyUI-KJNodes`, `ComfyUI-YCYY-InSPyReNet`, `comfyui_remove_background`).
- Runtime blockers were environmental, not import-related:
  - database lock: `user/comfyui.db.lock`
  - bind failure on `127.0.0.1:8199`

## Directory layout
Created:

```text
retouche_tests/
  inputs/
    png/
    jpg/
    eps/
    eps_rasterized/
  outputs/
    background_benchmark/
    prompt_closecut/
    subject_crop/
    cmyk_export/
  profiles/
  workflows/
    background_removal_benchmark.json
    prompt_segment_closecut.json
    subject_crop_from_mask.json
  reports/
    test_matrix.csv
```

## Workflow files

### 1) `workflows/background_removal_benchmark.json`
Purpose:
- compare baseline background-removal paths on one source image

Included model nodes:
- `RMBG` set to `BEN2`
- `RMBG` set to `RMBG-2.0`
- `BiRefNetRMBG` set to `BiRefNet-HR`

Outputs:
- RGBA + mask saves for each branch

Notes:
- Save prefixes include `__SOURCE__` placeholder for source stem.
- White/black previews are documented as post-step; you can add `EmptyImage + ImageCompositeMasked` branches if needed.

### 2) `workflows/prompt_segment_closecut.json`
Purpose:
- prompt-guided object isolation using `comfyui_segment_anything`

Included nodes:
- `SAMModelLoader (segment anything)`
- `GroundingDinoModelLoader (segment anything)`
- `GroundingDinoSAMSegment (segment anything)`
- `MaskBlur+` (optional softening)

Default prompt:
- `window blind`

Prompt set to test:
- `window blind`
- `roller shade`
- `curtain`
- `product`
- `main object`
- `foreground object`

### 3) `workflows/subject_crop_from_mask.json`
Purpose:
- crop around detected subject with multiple padding variants

Included nodes:
- `BiRefNetRMBG` (mask source)
- `MaskBoundingBox+` (bbox coordinates + cropped image)
- `BatchCropFromMask` branches with multipliers `1.05`, `1.10`, `1.15` (5/10/15% proxy)

Outputs:
- cropped RGBA images for each padding branch
- cropped mask images for each padding branch

Limitations:
- Aspect-ratio variants (1:1, 4:5, 3:2, 16:9) are not hardwired in this version.
- Add ratio enforcement via extra crop/resize nodes or a post-process script.

## Model paths
Node behavior was documented from installed READMEs/code. Auto-download occurs on first use for many models.

| Model | Source | Local path | Loaded by node | Notes |
|---|---|---|---|---|
| BiRefNet | https://huggingface.co/ZhengPeng7/BiRefNet | `models/RMBG/BiRefNet` | `BiRefNetRMBG` (ComfyUI-RMBG) | auto/manual supported |
| BiRefNet_HR | https://huggingface.co/ZhengPeng7/BiRefNet_HR | `models/RMBG/BiRefNet` (file `BiRefNet-HR.safetensors`) | `BiRefNetRMBG` | auto/manual supported |
| BEN2 | https://huggingface.co/PramaLLC/BEN2 | `models/RMBG/BEN2` | `RMBG` | auto/manual supported |
| RMBG-2.0 | https://huggingface.co/briaai/RMBG-2.0 | `models/RMBG/RMBG-2.0` | `RMBG` | license check required |
| InSPyReNet base/fast | transparent-background ckpts | `models/RMBG/INSPYRENET` (RMBG path) and/or node-specific cache | `RMBG` / YCYY node | verify exact file names per node |
| SAM (segment_anything) | Meta SAM weights | `models/sams` | `SAMModelLoader (segment anything)` | manual download recommended for deterministic setup |
| GroundingDINO | ShilongLiu/IDEA models | `models/grounding-dino` | `GroundingDinoModelLoader` | config + weights required |
| SAM2 (RMBG) | 1038lab/sam2 | `models/sam2` | `SAM2Segment` | auto/manual supported |

Current workspace already had:
- `models/BiRefNet/*` from `ComfyUI-BiRefNet` node (separate from RMBG model path expectations).

## Scripts

### EPS rasterization
File:
- `tools/rasterize_eps.py`

CLI:
```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python tools/rasterize_eps.py \
  retouche_tests/inputs/eps/input.eps \
  --dpi 600 \
  --out retouche_tests/inputs/eps_rasterized/input_600dpi.png
```

Behavior:
- validates `.eps` / `.ps` extension
- tries Inkscape first
- falls back to ImageMagick (`magick`) second
- prints output path + dimensions
- fails clearly if neither backend works

### CMYK export
File:
- `tools/export_cmyk.py`

CLI:
```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python tools/export_cmyk.py \
  retouche_tests/outputs/subject_crop/sample_rgba.png \
  --src-profile retouche_tests/profiles/sRGB.icc \
  --dst-profile retouche_tests/profiles/USWebCoatedSWOP.icc \
  --out retouche_tests/outputs/cmyk_export/sample_cmyk.tif
```

Behavior:
- uses ImageMagick profile conversion
- validates input and ICC file paths
- writes CMYK TIFF output (LZW compressed)

## Test matrix
File:
- `retouche_tests/reports/test_matrix.csv`

Columns:
- `filename,input_type,input_width,input_height,input_dpi,preprocess,model,node,processing_width,processing_height,output_width,output_height,runtime_seconds,vram_peak_mb,mask_quality,edge_quality,crop_quality,print_suitability,issues,notes`

Issue tags:
- `halo`
- `jagged_edge`
- `lost_detail`
- `wrong_subject`
- `soft_mask`
- `background_leak`
- `color_shift`
- `alpha_artifact`
- `resize_loss`
- `license_blocker`
- `runtime_error`
- `vram_error`

## Recommended run sequence
1. Resolve any existing ComfyUI DB lock / port occupancy, then launch ComfyUI.
2. Run `background_removal_benchmark.json` on one PNG.
3. Run `prompt_segment_closecut.json` on one multi-object image and iterate prompts.
4. Run `subject_crop_from_mask.json` for 5/10/15% crop variants.
5. Rasterize one EPS at 300 and 600 DPI and re-run steps 2-4.
6. Export a validated output to CMYK TIFF with agreed destination ICC profile.
7. Fill `reports/test_matrix.csv` and compare quality/speed.

## Licensing and commercial-use caveats
- Treat RMBG-2.0 as `review` until legal confirms current licensing for your deployment model.
- Verify all model licenses (BEN2, BiRefNet variants, GroundingDINO/SAM stacks) before production commercialization.

## Recommendation summary (current)
- Best first background-removal candidate: `BiRefNetRMBG` (`BiRefNet-HR`) with BEN2 as benchmark comparator.
- Best prompt-guided close-cut candidate: `GroundingDinoSAMSegment (segment anything)` with prompt/threshold tuning.
- Best crop workflow candidate: `BiRefNet-HR mask -> BatchCropFromMask (1.05/1.10/1.15)`.
- Open blockers:
  - Final model quality ranking pending real-image runs and matrix scores.
  - CMYK profile must be confirmed by printer/vendor.
  - RMBG-2.0 license status needs explicit business/legal check.
