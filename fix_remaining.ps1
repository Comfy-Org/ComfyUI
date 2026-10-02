# fix_remaining.ps1 — completes the 2026-07-27 workflow audit remediation.
# Downloads verified-missing models, repoints two workflow JSONs to models that
# exist on disk, and quarantines junk files (nothing is deleted).
# All URLs were verified HTTP 200 on huggingface.co on 2026-07-27.
# Safe to re-run: finished downloads are skipped, partial downloads resume.

$ErrorActionPreference = 'Continue'
$root  = 'D:\ComfyUI312\ComfyUI'
$wf    = "$root\user\default\workflows"
$mdl   = "$root\models"
$quar  = 'D:\ComfyUI312\_quarantine'
$log   = "$root\fix_remaining.log"

Start-Transcript -Path $log -Append | Out-Null
$failures = @()

# ---------------------------------------------------------------- 1. downloads
# dest folder chosen from the loader node in the referencing workflow:
#   CheckpointLoaderSimple->checkpoints, LoraLoaderModelOnly->loras,
#   LatentUpscaleModelLoader->latent_upscale_models, LTXAVTextEncoderLoader->text_encoders,
#   UNETLoader->diffusion_models, ModelPatchLoader->model_patches, VAELoader->vae
$downloads = @(
    @{ Dest = "$mdl\checkpoints\ltx-2.3-22b-distilled-fp8.safetensors";               GB = 27.50
       Url  = 'https://huggingface.co/Lightricks/LTX-2.3-fp8/resolve/main/ltx-2.3-22b-distilled-fp8.safetensors' }
    @{ Dest = "$mdl\loras\ltx-2.3-22b-distilled-lora-384-1.1.safetensors";            GB = 7.08
       Url  = 'https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-distilled-lora-384-1.1.safetensors' }
    @{ Dest = "$mdl\latent_upscale_models\ltx-2.3-spatial-upscaler-x2-1.1.safetensors"; GB = 0.93
       Url  = 'https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors' }
    @{ Dest = "$mdl\text_encoders\gemma_3_12B_it_fp4_mixed.safetensors";              GB = 8.80
       Url  = 'https://huggingface.co/Comfy-Org/ltx-2/resolve/main/split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors' }
    @{ Dest = "$mdl\loras\qwen-360-diffusion-2512-int8-bf16-v2.safetensors";          GB = 0.70
       Url  = 'https://huggingface.co/ProGamerGov/qwen-360-diffusion/resolve/main/qwen-360-diffusion-2512-int8-bf16-v2.safetensors' }
    @{ Dest = "$mdl\diffusion_models\qwen_image_2512_bf16.safetensors";               GB = 38.05
       Url  = 'https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_2512_bf16.safetensors' }
    @{ Dest = "$mdl\model_patches\Z-Image-Turbo-Fun-Controlnet-Union.safetensors";    GB = 2.89
       Url  = 'https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union/resolve/main/Z-Image-Turbo-Fun-Controlnet-Union.safetensors' }
    @{ Dest = "$mdl\vae\flux2-vae.safetensors";                                       GB = 0.31
       Url  = 'https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors' }
)

$free = (Get-PSDrive D).Free / 1GB
$need = ($downloads | Where-Object { -not (Test-Path $_.Dest) } | Measure-Object -Property GB -Sum).Sum
Write-Host ("Disk check: need ~{0:N1} GB, free {1:N1} GB" -f $need, $free)
if ($need -gt ($free - 20)) { Write-Host 'ABORT: less than 20 GB headroom would remain.'; Stop-Transcript; exit 1 }

foreach ($d in $downloads) {
    $dest = $d.Dest; $part = "$dest.part"
    if (Test-Path $dest) { Write-Host "SKIP (exists): $dest"; continue }
    New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
    Write-Host ("DOWNLOAD ({0} GB): {1}" -f $d.GB, $d.Url)
    & curl.exe --fail -sS -L -C - --retry 5 --retry-delay 15 --connect-timeout 30 -o $part $d.Url
    if ($LASTEXITCODE -eq 0 -and (Test-Path $part)) {
        Move-Item -Force $part $dest
        Write-Host "OK: $dest"
    } else {
        Write-Host "FAILED (exit $LASTEXITCODE): $dest  -- .part kept for resume on re-run"
        $failures += $dest
    }
}

# ------------------------------------------------- 2. workflow JSON repoints
# Both target model files were confirmed present on disk before this script
# was written; backups go next to the originals as *.bak.
$edits = @(
    @{ File = "$wf\BadBoys_SDXL_i2i_twopass_v2.json"
       Old  = 'pornworks_bad_boys_sdxl\.safetensors'; New = 'pornworksBadBoysPhoto_v06.safetensors' }
    @{ File = "$wf\flux2_klein_9b_text2img.json"
       Old  = 'qwen_3_8b\.safetensors';               New = 'qwen_3_8b_fp8mixed.safetensors' }
)
foreach ($e in $edits) {
    if (-not (Test-Path $e.File)) { Write-Host "MISSING workflow: $($e.File)"; $failures += $e.File; continue }
    $raw = Get-Content -Raw $e.File
    if ($raw -match $e.Old) {
        Copy-Item $e.File "$($e.File).bak" -Force
        ($raw -replace $e.Old, $e.New) | Set-Content -NoNewline $e.File
        try { Get-Content -Raw $e.File | ConvertFrom-Json | Out-Null; Write-Host "REPOINTED: $($e.File)" }
        catch { Copy-Item "$($e.File).bak" $e.File -Force; Write-Host "ROLLED BACK (JSON broke): $($e.File)"; $failures += $e.File }
    } else { Write-Host "SKIP (already repointed): $($e.File)" }
}

# --------------------------------------------------------- 3. quarantine junk
New-Item -ItemType Directory -Force $quar | Out-Null
$junk = @(
    "$mdl\controlnet\elementor.4.1.3.zip",
    "$mdl\controlnet\elementor.4.1.3 (1).zip",
    "$mdl\controlnet\fireshot-chrome-plugin.exe",
    "$mdl\controlnet\zImageTurboControlnet_v10.zip",   # contains only a workflow JSON, not a model
    "$wf\files.zip",
    "$wf\New Text Document.txt"
)
foreach ($j in $junk) {
    if (Test-Path $j) { Move-Item $j $quar -Force; Write-Host "QUARANTINED: $j" }
}

# recovery key out of the ComfyUI tree entirely
$key = "$wf\matrixd recovery key.txt"
if (Test-Path $key) {
    $keyDest = "$env:USERPROFILE\Documents\matrixd recovery key.txt"
    Move-Item $key $keyDest -Force
    Write-Host "MOVED recovery key -> $keyDest"
}

# broken workflows out of the loadable set (kept, not deleted)
New-Item -ItemType Directory -Force "$wf\_broken" | Out-Null
foreach ($b in @("$wf\workflow.json", "$wf\image_flux2_text_to_image_9b.json")) {
    if (Test-Path $b) { Move-Item $b "$wf\_broken\" -Force; Write-Host "MOVED to _broken: $b" }
}

# ------------------------------------------------------------- 4. final check
Write-Host "`n===== VERIFICATION ====="
foreach ($d in $downloads) {
    if (Test-Path $d.Dest) {
        $gb = [math]::Round((Get-Item $d.Dest).Length / 1GB, 2)
        Write-Host ("PRESENT {0,8} GB  {1}" -f $gb, $d.Dest)
    } else { Write-Host ("ABSENT            {0}" -f $d.Dest) }
}
if ($failures.Count) {
    Write-Host "`nFAILURES ($($failures.Count)) — re-run this script to resume:"
    $failures | ForEach-Object { Write-Host "  $_" }
} else { Write-Host "`nAll steps completed." }
Stop-Transcript | Out-Null
