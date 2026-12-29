# Experimental image provenance

**VAE Decode** and **VAE Decode (Tiled)** default to embedding, including when the toggle is absent from an older API prompt. Turn off **embed_provenance** to keep the original pixels and precision. For later edits, turn it off and connect **Image Provenance Settings** to **Embed Image Provenance** after the final edit instead. Use **Read Image Provenance** and **Preview as Text** on the output of **Load Image** to inspect a saved file.

Connect **Image Provenance Settings** to either decoder to supply public provider, system, version and model labels totaling at most 111 UTF-8 bytes. Choose created or altered, and set the assistive flag only if the system is designed primarily as assistive technology. The node adds UTC time at embedding and a fresh random content UUID per still image or video clip. With no settings, the operator label defaults to ComfyUI, the system version comes from the backend, the model is unspecified and the action is assumed to be created. These defaults cannot determine the actual provider, model or edit history. Cached images retain their IDs. These labels are visible to anyone with the reader. Do not enter personal information. Save Image can separately store workflow metadata.

The experimental BP1 format repeats a grid of 40×40 bits. Each complete 8×8 block holds one bit. The 144-byte record includes padding and CRC, with 40 more bytes of Reed–Solomon parity, a public shuffle and 128 synchronization bits. These enable error correction and offset search after a crop. Optional recovery also tries other amplitudes, sharpening and common resize ratios. The reader retains earlier horizontal profiles for stills and video.

Still images use a diagonal low-frequency luminance coefficient. Its basis is the outer product of [7, 6, 4, 1, −1, −4, −6, −7] with itself. Both row and column sums are zero before clipping, avoiding a systematic vertical stripe signal in smooth gradients. The encoder samples up to 64×64 blocks. If at least 90% have a sum of absolute vertical green differences of 72 or more, it uses a step of 3060 in the integer projection, otherwise 2856. The reader checks both settings. This image-level choice replaces the fragile low-bit-only mark in flat areas. It changes more pixels and can add fine texture even in smooth skies. Clipping can disrupt the balance.

Use RGB or RGBA images of at least 320×320. The decoders warn and pass unsupported shapes through unchanged. Marking converts each frame to 8-bit pixels on CPU, preserves quantized alpha, checks the record, and returns float32 images on the original device. Patterning may still be visible in textured or noisy regions. Compression, cropping or editing can destroy the mark. The JSON array holds one unsigned claim or null per image. Anyone can copy or forge a claim. The reader cannot prove origin or legal compliance. There is no geographic policy enforcement.

## Optional reader recovery

Set `try_recovery` on **Read Image Provenance** or **Read Video Provenance**. This only changes inspection. No pixels are written and the encoder receives no new inputs. A quarter turn or reflection changes the placement and sign of the diagonal pattern in a predictable way, so the image reader checks all eight orientations during crop alignment. The clip reader checks the same orientations per frame and keeps their votes separate. It can take several times longer.

On stills up to eight megapixels the reader can also check a centered tile for a fixed-canvas rotation or shear. It tests both signs of 0.25°, 0.5°, 1°, 2°, 3°, 5°, 10°, 15°, 30° and 45°, plus horizontal and vertical shear up to 10 pixels of drift per 320 pixels. The pilot selects promising corrections for a second pass. These guesses can miss arbitrary angles, local distortion or combinations of edits. A successful match does not identify the actual transform.

Recovery can combine up to twelve strong complete tiles or aligned frames, weighting by agreement with the known pilot. On damaged evidence it can ask Reed–Solomon to treat different sets of uncertain bytes as missing. Every candidate still has to pass CRC-32, format and field validation. CRC-32 covers the record before the checksum, including padding. It cannot authenticate the publisher or detect a transplanted valid record.

For an uncropped still at least 640 pixels on each side and at most eight megapixels, recovery also tries to read the original claim after VAE reconstruction. It pools diagonal measurements from smoother blocks and estimates interference from adjacent cells on the repeated grid. With at least 98 of 128 pilot signs, it checks the record and can use the existing 320 parity bits to reconstruct 288 weak bit positions and up to two other errors. A complete record must still pass the CRC and field checks. This can be slower and it can fail, especially on small or textured inputs. The reader reports no partial labels. No latent, previous record, network service or new embedding is involved.

## Video

For temporal VAE output shaped [batch, frames, height, width, channels], both decoders share one record across the frames of each clip before flattening. Different batch members have distinct IDs. A four-dimensional IMAGE batch is ambiguous and keeps independent still-image records. To assemble a clip from such frames, disable intermediate embedding and connect **Embed Video Provenance** once after the last edit, before **Create Video**. It expects all frames of a single clip in order and requires settings. Avoid applying both paths to the same clip.

To inspect a saved file, connect **Load Video → Get Video Components → Read Video Provenance → Preview as Text** using the images output. The reader combines aligned votes across one sequence. It returns a single unsigned JSON object or null. Supply each clip separately. The image reader can miss individual frames even when the clip is readable.

Every raw video frame carries the record in one blue low bit per 8×8 block. Lossy encoding usually destroys that copy. To limit bitrate, frames 0, 5, 10 and so on also carry the same record in the mean red-difference chroma (BT.709 Cr) of 8×8 blocks. Each such frame uses two vertically centered 160×320 strips at the left and right complete block edges. The step is 12, capped at a shift of 9 for smooth blocks or 10 for textured ones. A NumPy pass adjusts red and green only on this fixed footprint. Blood handles the repeated low bits and still-image modulation. The odd interval alternates frame parity. Clips of two to five frames also mark frame 1. On frames 2, 7, 12 and so on the encoder samples block centers. If over a quarter of neighboring Cr differences exceed one step, it adds an extra copy offset by half the phase cycle. Busy color patterns can therefore cost more. Each carrier advances its own grid by 7 rows and 13 columns per copy. Pilot bits identify each phase without timecodes. The clip reader accumulates aligned votes separately by carrier and rejects conflicts between readable records. It also measures the inner 6×6 pixels of each chroma block separately to reduce interference from neighboring blocks after compression. It checks both BT.709 and BT.601 red-difference projections to tolerate lost color tags.

Short extracts can miss every strong copy. Cropping the sides, severe compression, saturated colors, motion or reframing can destroy the record. The stronger frames can add color blocks, flicker and bitrate. Unreadable splices can escape detection. There is no video export repair, audio marking, authentication or guarantee of recovery at a given CRF.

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
