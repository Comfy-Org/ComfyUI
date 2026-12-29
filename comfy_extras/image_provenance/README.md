# Experimental image provenance

Connect **Image Provenance Settings** to the optional input of **VAE Decode** or **VAE Decode (Tiled)**. Leaving the socket empty preserves the original pixels. If the workflow edits the decoded image, connect the settings to **Embed Image Provenance** after the last edit instead. Use **Read Image Provenance** and **Preview as Text** on the output of **Load Image** to inspect a saved file.

Supply public provider, system, version and model labels totaling at most 111 UTF-8 bytes. Choose created or altered, and set the assistive flag only if the system is designed primarily as assistive technology. The node adds UTC time at embedding and a fresh random content UUID per image. These labels are visible to anyone with the reader. Do not enter personal information. Save Image can separately store workflow metadata.

The experimental BP1 format repeats a grid of 40×40 bits across the image. Each 8×8 block encodes one bit in a low-frequency luminance coefficient. The record uses synchronization bits, a public permutation, Reed–Solomon error correction and a CRC. The reader can search for an offset grid after cropping and optionally try sharpening and common resize ratios.

Use RGB or RGBA images of at least 320×320. Marking converts each frame to 8-bit pixels on CPU, preserves quantized alpha, checks the record, and returns float32 images on the original device. Faint patterns may be visible on flat fields. Compression, cropping or editing can destroy the mark. The JSON array holds one unsigned claim or null per image. Anyone can copy or forge a claim. This is neither an authenticity check nor proof of regulatory compliance.

## Native code

The library is loaded only on use. The SHA-256 file pins the bundled libraries for Windows x64 (Visual C++ runtime) and macOS 15+ arm64. The hashes detect a mismatched checkout. They do not establish publisher identity. The loader makes no network requests. Install the updated ComfyUI requirements, including reedsolo.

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
