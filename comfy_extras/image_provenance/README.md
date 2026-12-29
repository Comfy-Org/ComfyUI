# Experimental image provenance

**VAE Decode** and **VAE Decode (Tiled)** default to embedding, including when the toggle is absent from an older API prompt. Turn off **embed_provenance** to keep the original pixels and precision. For later edits, turn it off and connect **Image Provenance Settings** to **Embed Image Provenance** after the final edit instead. Use **Read Image Provenance** and **Preview as Text** on the output of **Load Image** to inspect a saved file.

Connect **Image Provenance Settings** to either decoder to supply public provider, system, version and model labels totaling at most 111 UTF-8 bytes. Choose created or altered, and set the assistive flag only if the system is designed primarily as assistive technology. The node adds UTC time at embedding and a fresh random content UUID per still image or video clip. With no settings, the operator label defaults to ComfyUI, the system version comes from the backend, the model is unspecified and the action is assumed to be created. These defaults cannot determine the actual provider, model or edit history. Cached images retain their IDs. These labels are visible to anyone with the reader. Do not enter personal information. Save Image can separately store workflow metadata.

The experimental BP1 format repeats a grid of 40×40 bits across the image. Each 8×8 block carries one bit. In a smooth block the encoder sets only the low bit of the blue channel at (3, 3). The encoder also modulates a low-frequency luminance coefficient when the sum of 56 absolute vertical green differences reaches a threshold. For still images the encoder samples at most 64×64 blocks. If at least 90% reach 72, it raises the threshold from 72 to 288 to avoid mistaking fine grain for detail. This can weaken recovery on compressed crops. Video keeps the threshold at 72. The still reader checks both thresholds because cropping can change the distribution. The column-wise shifts preserve the texture measurement except when clipping occurs. Sparse bits have a much smaller vote during recovery and are fragile under lossy compression. The record uses synchronization bits, a public permutation, Reed–Solomon error correction and a CRC. The reader accepts the earlier uniform BP1 profile. It can search for an offset grid after cropping. Optional recovery also tries stronger texture thresholds, changes in coefficient amplitude, sharpening and common resize ratios.

Use RGB or RGBA images of at least 320×320. The decoders warn and pass unsupported shapes through unchanged. Marking converts each frame to 8-bit pixels on CPU, preserves quantized alpha, checks the record, and returns float32 images on the original device. Patterning may still be visible in textured or noisy regions. Compression, cropping or editing can destroy the mark. The JSON array holds one unsigned claim or null per image. Anyone can copy or forge a claim. The reader cannot prove origin or legal compliance. There is no geographic policy enforcement.

## Video

For temporal VAE output shaped [batch, frames, height, width, channels], both decoders share one record across the frames of each clip before flattening. Different batch members have distinct IDs. A four-dimensional IMAGE batch is ambiguous and keeps independent still-image records. To assemble a clip from such frames, disable intermediate embedding and connect **Embed Video Provenance** once after the last edit, before **Create Video**. It expects all frames of a single clip in order and requires settings. Avoid applying both paths to the same clip.

To inspect a saved file, connect **Load Video → Get Video Components → Read Video Provenance → Preview as Text** using the images output. The reader combines aligned votes across one sequence. It returns a single unsigned JSON object or null. Supply each clip separately. The image reader can miss individual frames even when the clip is readable.

The video profile increases the coefficient step from 1471 to 3400. The payload shifts by 7 block rows and 13 columns per frame on the repeating 40×40 grid. Pilot bits recover the phase independently in each frame, so a trim does not require an original timecode. The reader rejects conflicts between independently readable records. Unreadable frames and splices can escape detection. Screen motion, recompression and reframing can destroy the record. The stronger signal can increase bitrate and cause visible noise or flicker. There is no video export repair, audio marking, authentication or guarantee of recovery at a given CRF.

## PNG output check

During graph execution, **Save Image** and **Preview Image** check the pixels when the current graph retains a marked decoder or explicit embed output. They follow selected frame-order-preserving transforms, including core scaling, cropping, sharpening, blur, Upscale Image (using Model) and the generated input of SeedVR2 postprocessing. If a record is missing, the saver embeds the corresponding source frame's original record in a private copy and verifies it. The returned IMAGE matches that repair. An existing conflicting record produces a warning and is left intact. Disabling ordinary PNG metadata does not suppress pixel marking. Turn off the decoder toggle to opt out.

This is best effort. The check needs the matching source tensor in the execution cache. It cannot repair arbitrary custom nodes, composites, reordered batches, cache misses, external edits, direct calls outside the graph or video files. A reused ID identifies the source generation, not a unique derivative or an authenticated edit history. Use explicit final embedding when the workflow changes the meaning or authorship of the image.

## Native code

The library is loaded only on use. The SHA-256 file pins the bundled libraries for Windows x64 (Visual C++ runtime) and macOS 15+ arm64. The hashes detect a mismatched checkout. They do not establish publisher identity. Platforms without a bundled library use the same algorithm in NumPy. A missing or corrupt file for a listed target fails verification. The loader makes no network requests. Install the updated ComfyUI requirements, including reedsolo.

To review or rebuild, use [Blood 0.0.26](https://github.com/anomalyco/blood/releases/tag/v0.0.26) and run the following from this directory's `native` subdirectory. The compiler is pre-alpha. The Windows build used VS 2022 x64 Native Tools, Windows SDK 10.0.26100.0 and LLVM 20.1.8 with clang and lld-link on PATH.

```powershell
$env:BLOOD_TOOLCHAIN = "local"
$env:BLOOD_CPU = "x86-64"
blood test --offline
blood build pixelmark --offline --release --opt 3 --emit cdylib --emit-header pixelmark.h -o pixelmark.dll
Get-FileHash pixelmark.dll -Algorithm SHA256
```

On Apple Silicon use Xcode Command Line Tools.

```sh
export BLOOD_TOOLCHAIN=local
blood test --offline
blood build pixelmark --offline --release --opt 3 --emit cdylib --emit-header pixelmark.h -o pixelmark.dylib
shasum -a 256 pixelmark.dylib
```

These commands leave the tracked libraries untouched. To use a local build, place it under the matching target folder and update its entry in `SHA256SUMS` after review. On Linux the corresponding targets are `linux-x86_64/pixelmark.so` and `linux-aarch64/pixelmark.so`. Use the Unix build command with a .so output and add the appropriate checksum. No Linux prebuild is included. The runtime carries the [Blood MIT notice](native/BLOOD-LICENSE).
