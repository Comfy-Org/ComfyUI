#!/usr/bin/env python3
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


RGB_EXTS = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert RGB/RGBA image to CMYK TIFF using ICC profiles")
    parser.add_argument("input", type=Path, help="Input RGB/RGBA image")
    parser.add_argument("--src-profile", type=Path, required=True, help="Source ICC profile path (e.g. sRGB.icc)")
    parser.add_argument("--dst-profile", type=Path, required=True, help="Destination CMYK ICC profile path")
    parser.add_argument("--out", type=Path, required=True, help="Output CMYK TIFF path")
    return parser.parse_args()


def run(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def main() -> int:
    args = parse_args()

    input_path = args.input.expanduser().resolve()
    src_profile = args.src_profile.expanduser().resolve()
    dst_profile = args.dst_profile.expanduser().resolve()
    out_path = args.out.expanduser().resolve()

    if input_path.suffix.lower() not in RGB_EXTS:
        print(f"ERROR: Unsupported input extension: {input_path.suffix}", file=sys.stderr)
        return 2
    if not input_path.exists():
        print(f"ERROR: Input not found: {input_path}", file=sys.stderr)
        return 2
    if not src_profile.exists():
        print(f"ERROR: Source profile not found: {src_profile}", file=sys.stderr)
        return 2
    if not dst_profile.exists():
        print(f"ERROR: Destination profile not found: {dst_profile}", file=sys.stderr)
        return 2

    magick = shutil.which("magick")
    if not magick:
        print("ERROR: ImageMagick `magick` executable not found in PATH", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        magick,
        str(input_path),
        "-profile",
        str(src_profile),
        "-profile",
        str(dst_profile),
        "-compress",
        "LZW",
        str(out_path),
    ]

    code, out, err = run(cmd)
    if code != 0:
        print("ERROR: CMYK conversion failed", file=sys.stderr)
        print(err or out or "no error output", file=sys.stderr)
        return 1

    if not out_path.exists():
        print("ERROR: Conversion completed without output file", file=sys.stderr)
        return 1

    print(f"INPUT: {input_path}")
    print(f"SRC_PROFILE: {src_profile}")
    print(f"DST_PROFILE: {dst_profile}")
    print(f"OUTPUT: {out_path}")
    print("NOTE: Verify final proof with your print vendor's required ICC profile.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
